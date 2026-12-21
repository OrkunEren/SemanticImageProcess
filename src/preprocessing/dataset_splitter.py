from pathlib import Path
import csv
import random
from datetime import datetime
from PIL import Image

LINKS = Path(__file__).with_name("scene_links.csv")


def capture_time(path):
    with Image.open(path) as image:
        value = image.getexif().get_ifd(34665).get(36867)
    if not value:
        raise ValueError(f"Missing EXIF DateTimeOriginal: {path}")
    return datetime.strptime(value, "%Y:%m:%d %H:%M:%S")


def scene_groups(paths):
    # Five minutes of inactivity separates capture sessions.
    times = sorted((capture_time(path), path) for path in paths)
    sessions = {}
    previous = None
    for time, path in times:
        if previous is None or (time - previous).total_seconds() > 300:
            session = path.stem
        sessions[path.stem] = session
        previous = time

    # Freeze the reviewed dataset membership. Rebuild links for new images.
    with LINKS.open(newline="") as file:
        links = list(csv.reader(file))
    if len(sessions) != len(times) or {i for row in links for i in row[:2]} != set(sessions):
        raise ValueError("Image IDs changed. Regenerate scene_links.csv before splitting.")
    for left, right, _ in links:
        a, b = sessions[left], sessions[right]
        if a != b:
            sessions = {i: a if group == b else group for i, group in sessions.items()}
    groups = {}
    for _, path in times:
        groups.setdefault(sessions[path.stem], []).append(path)
    return list(groups.values())


def split_dataset(paired_files: dict[Path, Path], seed: int = 42, *,
                  train_ratio: float = 0.7, validation_ratio: float = 0.2):
    groups = scene_groups(paired_files)
    if len(groups) < 3:
        raise ValueError("Need at least three independent scene groups")
    random.Random(seed).shuffle(groups)
    # Keep one assignment for each reachable (train, validation) size.
    states = {(0, 0): ()}
    for group in groups:
        updated = {}
        for (t, v), assignment in states.items():
            for index, sizes in enumerate(((t + len(group), v), (t, v + len(group)), (t, v))):
                updated.setdefault(sizes, assignment + (index,))
        states = updated

    n = len(paired_files)
    targets = (n * train_ratio, n * validation_ratio, n * (1 - train_ratio - validation_ratio))

    def cost(pair):
        t, v = pair
        return sum((x - y) ** 2 for x, y in zip((t, v, n - t - v), targets))

    sizes = min((k for k in states if min(k) and sum(k) < n), key=cost)
    result = ({}, {}, {})
    for group, index in zip(groups, states[sizes]):
        result[index].update((path, paired_files[path]) for path in group)
    return result


def check_manifest(samples):
    paths = [path for pairs in samples.values() for path, _ in pairs]
    split = {path: name for name, pairs in samples.items() for path, _ in pairs}
    if len(paths) != len(split) or any(not pairs for pairs in samples.values()):
        raise ValueError("Duplicate samples or empty split")
    for group in scene_groups(paths):
        if len({split[path] for path in group}) != 1:
            raise ValueError("Scene leakage in manifest. Run prepare_dataset.py again.")
