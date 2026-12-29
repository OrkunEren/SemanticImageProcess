"""Semantic segmentation for aerial imagery."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def config_dir(root: Path = PROJECT_ROOT) -> Path:
    """Find project settings, including the flat layout of older workspaces."""
    folder = root / "configs"
    return folder if folder.is_dir() else root
