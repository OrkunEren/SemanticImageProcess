import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import yaml

from src.config import CONFIG_PATH, load_config, validate_resume_config
from src.d16 import D16Loss, LOSS_CONFIG
from src.data_io import IGNORE_INDEX, LabelManager
from src.evaluation import SegmentationMetrics, validate_epoch
from src.model import (
    build_model, import_d16_checkpoint, initialize_from_checkpoint, load_checkpoint, save_checkpoint,
)


class ModelTests(unittest.TestCase):
    def test_unet_widths(self):
        for width, count in ((8, 486760), (16, 1942968), (32, 7763800)):
            with self.subTest(width=width):
                model = build_model("UNet", 24, base_channels=width)
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                self.assertEqual(model.bottleneck[0].out_channels, 16 * width)
                with torch.inference_mode():
                    out = model(torch.randn(1, 3, 35, 49))
                self.assertEqual(tuple(out.shape), (1, 24, 35, 49))

    def test_training_settings_and_legacy_width(self):
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8"))
        settings = config["training"]
        settings.update(taxonomy="standard", init_checkpoint=None, model="UNet",
                        batch_size=2, use_amp=False, resume_run=None)
        settings.pop("base_channels", None)
        settings.pop("amp_dtype", None)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.yml"

            def read():
                path.write_text(yaml.safe_dump(config), encoding="utf8")
                return load_config(path)["training"]

            previous = read()
            self.assertEqual(previous["base_channels"], 32)
            self.assertEqual(previous["amp_dtype"], "fp16")
            settings.update(base_channels=32, batch_size=4, use_amp=True, resume_run="prior",
                            amp_dtype="bf16")
            current = read()
            self.assertEqual((current["batch_size"], current["use_amp"]), (4, True))
            self.assertEqual(current["amp_dtype"], "bf16")
            validate_resume_config(previous, current)
            for key, value in (("base_channels", 16), ("model", "SimpleCNN"),
                               ("seed", previous["seed"] + 1)):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    validate_resume_config(previous, {**current, key: value})
            for key, value in (("base_channels", 0), ("base_channels", -8),
                               ("base_channels", 12), ("base_channels", True),
                               ("base_channels", 16.0), ("batch_size", 0), ("use_amp", "false"),
                               ("amp_dtype", "bad"), ("amp_dtype", False)):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    settings.update(current)
                    settings[key] = value
                    read()

    def test_d16_experiment_recovers_best_and_class_scores(self):
        # Simulate an older run that stored percentages and separate per-epoch JSON.
        model = build_model("UNet", 16, 8)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        model.head.bias.sum().backward()
        optimizer.step()
        loss = D16Loss([1] * 256)
        cfg = dict(epochs=3, learning_rate=0.001, seed=42, patch_size=[16, 16])
        history = []
        with TemporaryDirectory() as folder:
            cp = Path(folder) / "checkpoints"
            cp.mkdir()
            for epoch, score, name in [(1, 40, "best"), (2, 25, "last")]:
                history.append(dict(epoch=epoch, miou=score, accuracy=70, val_loss=0.5,
                                    train_loss=0.4, train_s=3, val_s=2))
                torch.save(dict(model_state_dict=model.state_dict(), base_channels=8,
                                optimizer_state_dict=optimizer.state_dict(), stage="complete",
                                epoch=epoch, best_epoch=1, seed=42, patch_size=[16, 16],
                                history=history, loss_config=LOSS_CONFIG, taxonomy=loss.taxonomy),
                           cp / f"{name}.pt")
            scores = dict(epoch=2, miou=25, iou=[25] * 14 + [None], rough_iou=50)
            (cp.parent / "epoch-02.json").write_text(json.dumps(scores))
            args = (cp / "last.pt", model, optimizer, None, cfg, loss)
            records, ious, best, epoch = import_d16_checkpoint(*args)
            self.assertEqual((best, epoch), (cp / "best.pt", 1))
            self.assertEqual([r["mean_iou"] for r in records], [0.4, 0.25])
            self.assertTrue(math.isnan(ious[14]))
            self.assertEqual((ious[0], ious[15]), (0.25, 0.50))
            cfg["learning_rate"] = 0.0004
            with self.assertRaisesRegex(ValueError, "learning_rate"):
                import_d16_checkpoint(*args)

    def test_checkpoint_stores_width_and_rejects_incompatible_model(self):
        model = build_model("UNet", 24, base_channels=16)
        device = torch.device("cpu")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            save_checkpoint(
                path, model, torch.optim.Adam(model.parameters()), torch.amp.GradScaler("cuda", enabled=False),
                epoch=1, train_loss=1.0, val_loss=1.0, val_metrics={}, best_miou=0.0,
                model_name="UNet", batch_size=4, use_amp=False
            )
            saved = load_checkpoint(path, model, device)
            self.assertEqual(saved["base_channels"], 16)
            self.assertEqual(saved["batch_size"], 4)
            self.assertFalse(saved["use_amp"])
            legacy = build_model("UNet", 24)
            with self.assertRaisesRegex(ValueError, "base_channels=16"):
                load_checkpoint(path, legacy, device)
            torch.save({"model_name": "UNet", "model_state_dict": legacy.state_dict()}, path)
            load_checkpoint(path, legacy, device)
            with self.assertRaisesRegex(ValueError, "base_channels=32"):
                load_checkpoint(path, model, device)

    def test_dense_logits_and_gradients(self):
        for name in ("UNet", "SimpleCNN"):
            with self.subTest(name=name):
                model = build_model(name, 5)
                logits = model(torch.randn(1, 3, 35, 49))
                self.assertEqual(tuple(logits.shape), (1, 5, 35, 49))
                loss = torch.nn.functional.cross_entropy(
                    logits, torch.randint(5, (1, 35, 49))
                )
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))

    def test_model_config(self):
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yml"
            config["training"].pop("taxonomy", None)
            config["training"].pop("model", None)
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(load_config(path)["training"]["model"], "SimpleCNN")
            config["training"]["model"] = "unknown"
            path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, "training.model"):
                load_config(path)

    def test_legacy_and_mismatched_checkpoints(self):
        model = build_model("SimpleCNN", 24)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"model_state_dict": model.state_dict()}, path)
            load_checkpoint(path, model, torch.device("cpu"))
            torch.save({"model_name": "UNet"}, path)
            with self.assertRaisesRegex(ValueError, "UNet"):
                load_checkpoint(path, model, torch.device("cpu"))

    def test_finetune_restarts_with_only_the_matching_model_weights(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "checkpoints" / "best.pt"
            path.parent.mkdir()
            csv = root / "class_dict.csv"
            csv.write_text("name,r,g,b\ncar,1,2,3\nperson,4,5,6\n", encoding="utf8")
            labels = LabelManager(csv)
            model = build_model("SimpleCNN", 2)
            target = build_model("SimpleCNN", 2)
            saved = {
                "model_state_dict": model.state_dict(), "model_name": "SimpleCNN",
                "epoch": 32, "optimizer_state_dict": {"old": "unusable"},
            }
            torch.save(saved, path)
            self.assertIsNone(initialize_from_checkpoint(path, target, labels))
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, target.state_dict()[key]))

            saved["model_state_dict"]["conv1.bias"][0] = float("nan")
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                initialize_from_checkpoint(path, target, labels)

            csv.write_text("name,r,g,b\nperson,4,5,6\ncar,1,2,3\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "class.*order"):
                initialize_from_checkpoint(path, target, labels)

    def test_finetune_and_resume_are_distinct(self):
        config = load_config()
        settings = config["training"]
        settings.update(init_checkpoint="saved/best.pt", resume_run=None)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yml"
            path.write_text(yaml.safe_dump(config), encoding="utf8")
            initial = load_config(path)["training"]
            settings["resume_run"] = "new_run"
            path.write_text(yaml.safe_dump(config), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "init_checkpoint"):
                load_config(path)
            settings["init_checkpoint"] = None
            path.write_text(yaml.safe_dump(config), encoding="utf8")
            validate_resume_config(initial, load_config(path)["training"])

    def test_ignore_pixels_and_absent_classes(self):
        metrics = SegmentationMetrics(4, torch.device("cpu"))
        metrics.update(
            torch.tensor([[0, 1, 2, 3]]),
            torch.tensor([[0, 0, 2, IGNORE_INDEX]]),
        )
        values = metrics.compute()
        self.assertAlmostEqual(values["pixel_accuracy"], 2 / 3)
        self.assertEqual(values["class_iou"][:3], [0.5, 0.0, 1.0])
        self.assertTrue(torch.isnan(torch.tensor(values["class_iou"][3])))
        self.assertAlmostEqual(values["mean_iou"], 0.5)

    def test_weighted_validation_loss_skips_unmapped_pixels(self):
        logits = torch.tensor([[[[0., 3.]], [[2., 0.]]], [[[2., 1.]], [[0., 0.]]]])
        masks = torch.tensor([[[1, IGNORE_INDEX]], [[1, 0]]])
        loss = torch.nn.CrossEntropyLoss(weight=torch.tensor([1., 4.]), ignore_index=IGNORE_INDEX)
        batches = [(logits[:1], masks[:1]), (logits[1:], masks[1:])]
        actual, values = validate_epoch(torch.nn.Identity(), batches, loss, torch.device("cpu"), 2)
        self.assertAlmostEqual(actual, loss(logits, masks).item(), places=6)
        self.assertAlmostEqual(values["pixel_accuracy"], 2 / 3)
