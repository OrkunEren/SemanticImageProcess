from pathlib import Path
import random



def split_dataset(
    paired_files: dict[Path, Path],
    seed: int = 42,
) -> tuple[dict[Path, Path], dict[Path, Path], dict[Path, Path]]:

    pairs = sorted(paired_files.items())

    rng = random.Random(seed)
    rng.shuffle(pairs)

    total_pairs = len(pairs)
    train_size = int(total_pairs * 0.7)
    validate_size = int(total_pairs * 0.2)

    train_pairs = dict(pairs[:train_size:])
    validate_pairs = dict(pairs[train_size:train_size+validate_size])
    test_pairs = dict(pairs[train_size+validate_size:])
    return train_pairs, validate_pairs, test_pairs




