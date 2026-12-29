"""No network, GUI or optimization. Simulate Hub streams with small, labeled images."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import yaml

from src.config import CONFIG_PATH, load_config
from src.data_io import (
    GLOBAL_CSV, IGNORE_INDEX, LabelManager, MaskEncoder, external_manifest_path,
    load_training_samples, read_mask,
)
from src.dataset import build_dataset_cache
from src.hf_import import import_huggingface, survey_huggingface


def pair(value, *, scene="scene_05", modality="RGB"):
    return {"image": Image.new("RGB", (4, 4), (value, 24, 24)),
            "label": Image.fromarray(np.array([[0, 1, 17, 99]] * 4, np.uint8)),
            "scene": scene, "modality": modality}


class ImportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        csv_file = self.root / GLOBAL_CSV
        csv_file.write_bytes(CONFIG_PATH.with_name("class_dict.csv").read_bytes())
        self.labels = LabelManager(csv_file)
        self.config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8-sig"))
        self.config["training"].update(patch_size=[2, 2], input_mode="patch", dataset_mode="legacy", taxonomy="standard",
                                       patch_sampling=False, init_checkpoint=None, resume_run=None)
        self.config["huggingface"] = dict(enabled=True, sources=[{
            "dataset": "markus-42/SegFly", "max_images": 2, "scan_limit": 8,
            "class_map": {1: "paved-area", 17: "roof"}, "filters": {"altitude": ["30m", "40m"]},
        }])
        self.src = self.config["huggingface"]["sources"][0]
        self.manifest = self.root / "metadata/manifest.csv"
        self.manifest.parent.mkdir()
        self.original = ("split,image_path,mask_path\ntrain,a.jpg,a.png\n"
                         "validation,b.jpg,b.png\ntest,c.jpg,c.png\n")
        self.manifest.write_text(self.original, encoding="utf8")

    def normalized(self):
        path = self.root / "config.yml"
        path.write_text(yaml.safe_dump(self.config), encoding="utf8")
        return load_config(path)

    def test_duplicate_source_id_in_yaml_is_rejected(self):
        path = self.root / "config.yml"
        path.write_text("class_map: {6: grass, 6: tree}\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Duplicate YAML key"):
            load_config(path)

    def test_disabled_import_and_old_configs(self):
        del self.config["huggingface"]
        cfg = self.normalized()
        with patch("src.hf_import._stream_source") as load:
            with self.assertRaisesRegex(ValueError, "enabled"):
                import_huggingface(self.root, cfg)
            load.assert_not_called()
        self.assertFalse((self.root / "external_data").exists())

    def test_limits_filters_scene_protection_remap_and_offline_reuse(self):
        def rows():
            for r in [pair(1, scene="scene_06"), pair(2, scene="scene_09"),
                      pair(3, modality="thermal"), pair(4), pair(5), pair(5), pair(6)]:
                r["altitude"] = "50m" if r["image"].getpixel((0, 0))[0] == 4 else "40m"
                yield r
            raise AssertionError("Read past requested pair count")

        cfg = self.normalized()
        with patch("src.hf_import._stream_source", return_value=rows()) as load:
            path = import_huggingface(self.root, cfg)
            self.assertEqual(import_huggingface(self.root, cfg), path)
            load.assert_called_once()
        with path.open(encoding="utf-8") as f:
            self.assertEqual([r["row"] for r in csv.DictReader(f)], ["4", "6"])
        with patch("src.data_io.check_manifest") as check, patch("src.hf_import._stream_source") as stream:
            samples = load_training_samples(self.root, cfg, self.labels)
            check.assert_called_once()
            stream.assert_not_called()
        self.assertEqual([len(v) for v in samples.values()], [3, 1, 1])
        self.assertEqual(samples["validation"][0][0].name, "b.jpg")
        self.assertEqual(samples["test"][0][0].name, "c.jpg")
        self.assertEqual(self.manifest.read_text(encoding="utf8"), self.original)
        mask = read_mask(samples["train"][1][1])
        encoder = MaskEncoder(self.labels.color_to_id)
        with self.assertRaisesRegex(ValueError, "RGB"):
            encoder.encode(mask)
        self.assertEqual(encoder.encode(mask, allow_ignore=True)[0].tolist(),
                         [IGNORE_INDEX, 1, 9, IGNORE_INDEX])
        tiled = build_dataset_cache({"train": samples["train"][1:]}, self.labels.color_to_id,
                                    self.root / "cache", (2, 2), patch_mode=True)
        self.assertEqual(len(tiled["train"]), 8)

    def test_multiple_sources_paletted_and_rgb_masks(self):
        self.src.update(dataset="tests/ids", max_images=1, filters={})
        self.config["huggingface"]["sources"].append({
            "dataset": "tests/rgb", "image_column": "photo", "mask_column": "mask",
            "class_map": {"4,5,6": "car"}, "max_images": 2,
        })
        cfg = self.normalized()
        indexed = pair(0)
        indexed["label"] = indexed["label"].convert("P")
        colors = [{"photo": pair(v)["image"], "mask": Image.new("RGB", (4, 4), (4, 5, 6))}
                  for v in [1, 2]]
        with patch("src.hf_import._stream_source", side_effect=[[indexed], colors]):
            path = import_huggingface(self.root, cfg)
        masks = sorted((path.parent / "masks").glob("*.png"))
        self.assertEqual(len(masks), 3)
        self.assertEqual(read_mask(masks[0])[0, 2], 9)
        self.assertEqual(read_mask(masks[1])[0, 0], 17)

    def test_no_partial_import_after_exhaustion_or_size_error(self):
        self.src.update(dataset="tests/ids", filters={}, scan_limit=2)
        cfg = self.normalized()
        broken = dict(pair(2), label=Image.new("L", (2, 1), 1))
        missing = dict(pair(4), label=Image.new("L", (4, 4), 0))
        for rows, reason in [([pair(1), missing, pair(3)], "only 1/2"),
                             ([pair(1), broken], "size mismatch")]:
            with patch("src.hf_import._stream_source", return_value=rows):
                with self.assertRaisesRegex(ValueError, reason):
                    import_huggingface(self.root, cfg)
            self.assertFalse(external_manifest_path(self.root, cfg).parent.exists())
            self.assertFalse(list((self.root / "external_data").iterdir()))

    def test_bad_config_before_download(self):
        for key, bad in (("max_images", 0), ("max_images", True), ("max_images", 1.5),
                         ("split", "test"), ("split", "validation"), ("dataset", "../test"),
                         ("scan_limit", 1), ("filters", {"image": []}), ("class_map", {})):
            with self.subTest(key=key, bad=bad), patch.dict(self.src, {key: bad}):
                with self.assertRaises(ValueError):
                    self.normalized()
        self.src["class_map"] = {17: "not-a-project-class"}
        with patch("src.hf_import._stream_source") as load:
            with self.assertRaisesRegex(ValueError, "unknown project class"):
                import_huggingface(self.root, self.normalized())
            load.assert_not_called()

    def test_source_change_requires_new_import(self):
        self.src.update(dataset="tests/ids", filters={})
        cfg = self.normalized()
        with patch("src.hf_import._stream_source", return_value=[pair(1), pair(2)]):
            imported = import_huggingface(self.root, cfg)
        self.src["max_images"] = 1
        cfg = self.normalized()
        self.assertNotEqual(imported, external_manifest_path(self.root, cfg))
        with patch("src.data_io.check_manifest"), self.assertRaisesRegex(FileNotFoundError, "import-hf"):
            load_training_samples(self.root, cfg, self.labels)


    def test_identical_global_channels_for_different_source_ids(self):
        self.src.update(dataset="tests/one", filters={}, max_images=1, class_map={3: "grass"})
        self.config["huggingface"]["sources"].append({
            "dataset": "tests/two", "class_map": {6: 3, 17: 9}, "max_images": 1,
        })
        a = dict(pair(1), label=Image.new("L", (4, 4), 3))
        b = dict(pair(2), label=Image.fromarray(np.array([[6, 17, 13, 0]]*4, dtype=np.uint8)))
        with patch("src.hf_import._stream_source", side_effect=[[a], [b]]):
            manifest = import_huggingface(self.root, self.normalized())
        files = sorted((manifest.parent / "masks").glob("*.png"))
        self.assertEqual(read_mask(files[0])[0].tolist(), [3, 3, 3, 3])
        self.assertEqual(read_mask(files[1])[0].tolist(), [3, 9, 255, 255])
        with patch.dict(self.src, class_map={18: 255}), self.assertRaisesRegex(ValueError, "unknown project class"):
            import_huggingface(self.root, self.normalized())

    def test_survey_is_mask_only_and_uses_merged_pixel_counts(self):
        self.src.update(max_images=2, filters={}, class_map={1: 1, 2: 1, 6: 3},
                        parquet_shards=1, max_per_scene=1, min_labeled_fraction=0.25,
                        min_class_fraction=0.30, target_images={"paved-area": 1, "grass": 1})
        def sample(vals, scene):
            return dict(pair(0, scene=scene), image=lambda: self.fail("Read RGB during survey"),
                        label=Image.fromarray(np.array(vals, np.uint8).reshape(4, 4)))
        rows = [sample([6] + [0]*15, "scene_02"), sample([1]*4 + [2]*4 + [0]*8, "scene_03"),
                sample([1]*16, "scene_03"), sample([6]*16, "scene_01")]
        self.config["huggingface"]["enabled"] = False
        with patch("src.hf_import.segfly_candidates", return_value=rows):
            report = survey_huggingface(self.root, self.normalized())["reports"][0]
        self.assertEqual(report["skipped"]["low_coverage"], 1)
        self.assertEqual(report["available_images"]["paved-area"], 2)
        self.assertEqual(report["images"], {"grass": 1, "paved-area": 1})
        self.assertEqual(report["shortfalls"], {})
        self.assertFalse((self.root / "external_data").exists())

    def test_near_duplicates_and_fallback(self):
        self.src.update(dataset="tests/other", filters={}, near_duplicate_similarity=0.96)
        rng = np.random.default_rng(172)
        a = rng.integers(10, 240, size=(80, 80, 3), dtype=np.uint8)
        images = [a, a, np.roll(a, 4, axis=0) + 4, 255-a]
        rows = [dict(image=Image.fromarray(x), label=Image.new("L", (80, 80), 1)) for x in images]
        with patch("src.hf_import._stream_source", return_value=rows):
            path = import_huggingface(self.root, self.normalized())
        with path.open(encoding="utf8") as f:
            self.assertEqual([r["row"] for r in csv.DictReader(f)], ["0", "3"])
        stats = json.loads((path.parent / "selection.json").read_text())[0]
        self.assertEqual(stats["skipped"], {"exact_duplicate": 1, "near_duplicate": 1})

    def test_scene_cap_and_class_targets_validation(self):
        self.src.update(max_per_scene=1, filters={}, target_images={"roof": 1})
        with patch("src.hf_import._stream_source", return_value=[pair(0), pair(1)]):
            with self.assertRaisesRegex(ValueError, "only 1/2"):
                import_huggingface(self.root, self.normalized())
        self.src["target_images"] = {"person": 2}
        with patch("src.hf_import._stream_source") as fetch:
            with self.assertRaisesRegex(ValueError, "missing from class_map"):
                import_huggingface(self.root, self.normalized())
            fetch.assert_not_called()


class SegFlyParquetTests(unittest.TestCase):
    def test_survey_and_lazy_rgb(self):
        from io import BytesIO
        from types import SimpleNamespace
        import pyarrow as pa
        import pyarrow.parquet as pq
        from src.hf_import import segfly_candidates

        def png(mode, value):
            f = BytesIO()
            Image.new(mode, (4, 4), value).save(f, "PNG")
            return {"bytes": f.getvalue(), "path": None}

        # Mix eligible and held-out scenes, plus a non-RGB shard.
        shards = {}
        for i, (scene, modality) in enumerate([("01", "RGB"), ("06", "RGB"),
                                                ("02", "thermal"), ("05", "RGB")]):
            f = BytesIO()
            table = pa.table({
                "scene": ["scene_" + scene] * 3, "modality": [modality] * 3, "altitude": ["30m"] * 3,
                "label": [png("L", j + 3) for j in range(3)],
                "image": [png("RGB", (i, j, 5)) for j in range(3)],
            })
            pq.write_table(table, f, row_group_size=2)
            shards[f"data/train-{i}.parquet"] = f.getvalue()
        info = SimpleNamespace(sha="fixed", siblings=[SimpleNamespace(rfilename=p) for p in shards])
        src = dict(dataset="markus-42/SegFly", split="train", image_column="image",
                   mask_column="label", filters={}, parquet_budget_mib=1, parquet_shards=4, scan_limit=5)

        def open_file(path, mode, cache_type):
            self.assertEqual((mode, cache_type), ("rb", "none"))
            name = path.split("@fixed/")[1]
            return BytesIO(shards[name])

        with patch("huggingface_hub.HfApi.dataset_info", return_value=info), \
                patch("huggingface_hub.HfFileSystem.open", side_effect=open_file) as opened:
            stats = {}
            rows = list(segfly_candidates(src, stats))
            self.assertEqual(stats["shards_probed"], 4)
            self.assertEqual(stats["eligible_groups"], 4)
            self.assertEqual([r["scene"][-1] for r in rows], list("15151"))
            self.assertEqual([r["label"].getpixel((0, 0)) for r in rows], [3, 3, 4, 4, 5])
            self.assertEqual(opened.call_count, 4 + 3)  # four footers and three label groups
            before = stats["bytes_requested"]
            self.assertEqual(rows[0]["image"]().getpixel((0, 0)), (0, 0, 5))
            self.assertGreater(stats["bytes_requested"], before)
            after = stats["bytes_requested"]
            self.assertEqual(rows[2]["image"]().getpixel((0, 0)), (0, 1, 5))
            self.assertEqual(stats["bytes_requested"], after)
            self.assertEqual(opened.call_count, 4 + 3 + 1)
            with self.assertRaisesRegex(ValueError, "parquet_budget_mib"):
                list(segfly_candidates(dict(src, parquet_budget_mib=0), {}))
