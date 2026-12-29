"""The same semantic classes must reach the same output channels from every source."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from src.data_io import GLOBAL_CSV, IGNORE_INDEX, LabelManager, MaskEncoder, collect_pairs, global_labels


class GlobalLabelsTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.csv = self.root / GLOBAL_CSV

    def test_pairing_requires_matching_unique_stems(self):
        images, masks = self.root / "images", self.root / "masks"
        images.mkdir()
        masks.mkdir()
        image = images / "a.JPG"
        mask = masks / "a.png"
        image.touch()
        mask.touch()
        self.assertEqual(collect_pairs(images, masks), {image: mask})
        (images / "b.jpeg").touch()
        with self.assertRaisesRegex(ValueError, "Missing masks"):
            collect_pairs(images, masks)
        (images / "a.jpeg").touch()
        with self.assertRaisesRegex(ValueError, "Duplicate file"):
            collect_pairs(images, masks)

    def test_current_ids_and_old_checkpoints(self):
        project = Path(__file__).resolve().parents[1]
        labels = global_labels(project)
        self.assertEqual(labels.num_classes, 24)
        for name, expected in {"grass": 3, "roof": 9, "person": 15, "car": 17}.items():
            self.assertEqual(labels.name_to_id[name], expected)
            self.assertEqual(labels.labels[expected].name, name)
        header = "name,r,g,b\n"
        entries = [f"{v.name},{v.color[0]},{v.color[1]},{v.color[2]}\n" for v in labels.labels]
        self.csv.write_text(header + "".join(entries), encoding="utf-8")
        labels.check_snapshot(self.root)
        entries[3], entries[6] = entries[6], entries[3]
        self.csv.write_text(header + "".join(entries), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "class names, order"):
            labels.check_snapshot(self.root)

    def test_explicit_ids_survive_reordering(self):
        self.csv.write_text("id,name,r,g,b\n1,grass,0,102,0\n0,soil,1,2,3\n", encoding="utf-8")
        labels = global_labels(self.root)
        self.assertEqual(labels.name_to_id, {"soil": 0, "grass": 1})
        self.assertEqual(labels.labels[1].color, (0, 102, 0))
        self.csv.write_text("id,name,r,g,b\n0,soil,1,2,3\n1,grass,0,102,0\n", encoding="utf-8")
        labels.check_snapshot(self.root)
        self.csv.write_text("name,r,g,b\ngrass,0,102,0\n", encoding="utf-8")
        self.assertEqual(LabelManager(self.csv).name_to_id["grass"], 0)
        with self.assertRaisesRegex(ValueError, "explicit id"):
            global_labels(self.root)

    def test_invalid_ids_and_ignore_color(self):
        for row in ("0,grass,0,102,0", "3,grass,0,102,0", "-1,grass,0,102,0",
                    "255,grass,0,102,0", "1,grass,255,0,255", ",grass,0,102,0"):
            self.csv.write_text(f"id,name,r,g,b\n0,soil,1,2,3\n{row}\n", encoding="utf-8")
            with self.subTest(row=row), self.assertRaises(ValueError):
                global_labels(self.root)

    def test_external_masks_only_allow_known_ids_and_ignore(self):
        encoder = MaskEncoder({(0, 0, 0): 0, (0, 102, 0): 3})
        ids = np.array([[0, 3, IGNORE_INDEX]], dtype=np.uint8)
        out = encoder.encode(ids, allow_ignore=True)
        np.testing.assert_array_equal(out, ids)
        self.assertFalse(np.shares_memory(out, ids))
        with self.assertRaises(ValueError):
            encoder.encode(ids)
        with self.assertRaisesRegex(ValueError, "global class ID"):
            encoder.encode(np.array([[1, 4]], dtype=np.uint8), allow_ignore=True)
        rgb = np.array([[[0, 0, 0], [0, 102, 0], [255, 0, 255]]], dtype=np.uint8)
        np.testing.assert_array_equal(encoder.encode(rgb, allow_ignore=True), ids)
        with self.assertRaises(ValueError):
            encoder.encode(rgb)
