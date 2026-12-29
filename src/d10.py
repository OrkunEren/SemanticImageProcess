"""B labels and training objective. Dataset masks already contain final class IDs."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import PROJECT_ROOT
from .data_io import code

DATA = Path("datasets/d10_b_roof_v2")
BASELINE = Path("outputs/checkpoints/B44.pt")
B44_SHA = "3961b550f6b91505d2bdc168ea0fe80d7ad09a23bf44f11215978bed9b015b91"
INDEX_SHA = "23ca8d4b5ad332e4a70273c6808a0ede86d12fda60e1b325a50c5790264db248"
NAMES = ["Landing Ground", "Living Being", "Vehicle", "Bicycle", "Structure",
         "Vegetation", "Barrier / Obstacle", "Pole", "Water", "Conditional Natural Surface"]
GROUPS = ((0,), (1, 2, 3, 5, 6, 7, 8), (4, 9))
STATES = ["Candidate", "Non-landable", "Conditional"]
SEMANTIC_COLORS = np.array([
    (57, 179, 144), (238, 51, 78), (65, 103, 165), (150, 81, 170), (240, 156, 77),
    (52, 114, 66), (168, 91, 45), (119, 92, 107), (40, 168, 232), (227, 198, 92),
], dtype=np.uint8)
DECISION_COLORS = np.array([(21, 161, 116), (221, 64, 83), (244, 183, 52)], dtype=np.uint8)

CODES = ("D01 D02 D03 D04 D09 M09 M11 M14 U02", "D15 D16 M05 U06", "D17 M13 U03 U07",
         "D18 M01", "D11 D12 M02 M08 U01", "D08 D19 D20 M12 U04",
         "D13 M03 D10 M10 D22 M04", "D14 M06", "D05 D07 M15", "D06 M07 U05")
LOOKUP = np.full(256, 255, np.uint8)
for i, row in enumerate(CODES):
    LOOKUP[[code(k) for k in row.split()]] = i
LOOKUP.setflags(write=False)


def check_baseline(root):
    path = root / BASELINE
    if hashlib.sha256(path.read_bytes()).hexdigest() != B44_SHA:
        raise ValueError("Unexpected B44 checkpoint")
    return path


def data_path(config):
    version = config.get("b_dataset", DATA.name)
    if version not in (DATA.name, "d10_b_segfly_v4"):
        raise ValueError("Unknown B dataset")
    return DATA.parent / version


def initial_weights(path, model=None):
    """Validate a B transfer and optionally load its weights without training state."""
    from .model import load_checkpoint

    if path.resolve() == (PROJECT_ROOT / BASELINE).resolve():
        raise ValueError("B44 is reserved for evaluation")
    if model is None:
        state = torch.load(path, map_location="cpu", weights_only=True)
    else:
        state = load_checkpoint(path, model, torch.device("cpu"))
    if (state.get("format") != "semantic-d10-v1" or state.get("variant") != "B"
            or state.get("model_name") != "UNet" or state.get("base_channels") != 32
            or state.get("names") != NAMES or state.get("groups") != [list(g) for g in GROUPS]
            or state.get("num_classes") != len(NAMES) or not isinstance(state.get("epoch"), int)):
        raise ValueError("Incompatible B model or semantic output order")
    if any(not torch.isfinite(t).all().item() for t in state["model_state_dict"].values()):
        raise ValueError("Non-finite B checkpoint weights")
    return state["epoch"]


def checkpoint_metadata(config):
    dataset = data_path(config)
    lookup = LOOKUP.tolist()
    if dataset != DATA:
        from .d10_mix import metadata
        lookup = metadata(PROJECT_ROOT / dataset)["lookup"]
    return dict(format="semantic-d10-v1", variant="B", seed=config["seed"], names=NAMES,
                lookup=lookup, states=STATES, groups=[list(g) for g in GROUPS],
                dataset=dataset.name, shape=config["patch_size"], patch_size=config["patch_size"],
                num_classes=len(NAMES), stage="complete", loss_config="weighted_ce_dice")


class B10Loss(nn.Module):
    """B44 weighted CE and present-class Dice. Exclude 255 from both terms."""
    def __init__(self, weights):
        super().__init__()
        self.register_buffer("weight", weights)

    def forward(self, logits, target):
        z = logits.float()
        active = target != 255
        idx = target.masked_fill(~active, 0)
        logp = z.log_softmax(1)
        mass = self.weight[idx] * active
        ce = -(logp.gather(1, idx.unsqueeze(1)).squeeze(1) * mass).sum() / mass.sum().clamp_min(1.)
        p = logp.exp() * active[:, None]
        onehot = torch.zeros_like(p).scatter_(1, idx[:, None], active[:, None].float())
        axes = (0, 2, 3)
        support = onehot.sum(axes)
        score = (2 * (onehot * p).sum(axes) + 1e-6) / (support + p.sum(axes) + 1e-6)
        valid = support > 0
        dice = ((1 - score) * valid).sum() / valid.sum().clamp_min(1)
        return .5 * (ce + dice)
