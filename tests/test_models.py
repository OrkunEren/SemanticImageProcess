from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import yaml

from src.config import CONFIG_PATH, load_config
from src.models.factory import build_model
from src.training.checkpoint import load_checkpoint


class ModelTests(unittest.TestCase):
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
