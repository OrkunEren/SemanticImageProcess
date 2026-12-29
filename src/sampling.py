"""Choose training tiles by epoch, class and scene without decoding image data."""
import csv
import hashlib
import logging
import random
from collections import Counter
from itertools import zip_longest
from types import SimpleNamespace

import numpy as np
import yaml

from . import config_dir
from .d16 import SOURCE_MAP
from .data_io import scene_links_path
from .label_pool import POOL_FILE, SOURCES

logger = logging.getLogger("segmentation.dataset")


def balanced_halves(groups, counts, priority, seed):
    """Partition each image once per two epochs, without replacement."""
    rng = random.Random(seed)
    frequency = (counts > 0).sum(axis=0)
    rank = np.argsort(frequency)
    scale = np.sqrt(np.maximum(frequency, 1))
    priority = list(priority)
    delta = np.zeros(len(frequency))
    halves = ([], [])

    def key(index):
        hist = counts[index]
        rare = next(c for c in rank if hist[c])
        return tuple(hist[priority] > 0), rare, tuple(hist[priority]), hist[rare]

    for start, size in groups:
        indices = list(range(start, start + size))
        rng.shuffle(indices)
        indices.sort(key=key)
        # Adjacent tiles with similar content go to opposite halves. Choose the
        # orientation that best balances class presence across the whole pool.
        options = []
        for parity in (0, 1):
            a, b = indices[parity::2], indices[1-parity::2]
            diff = delta + (counts[a] > 0).sum(0) - (counts[b] > 0).sum(0)
            cost = 5 * np.abs(diff[priority]).sum() + (np.abs(diff) / scale).sum()
            gap = abs(len(halves[0]) + len(a) - len(halves[1]) - len(b))
            options.append((gap, cost, rng.random(), a, b, diff))
        _, _, _, first, second, delta = min(options)
        halves[0].extend(first)
        halves[1].extend(second)
    return halves


def class_aware_halves(halves, groups, counts, focus, fraction, seed, cycle, priority=()):
    """Borrow exact positives from the other half without growing either epoch."""
    if not fraction or not focus:
        return halves
    rng = np.random.default_rng(cycle)
    # Only one of two fixed sets may give up its place this cycle. The other set
    # stays in the base sample, so two consecutive complete cycles cover every tile.
    parity = ((cycle - seed) // 2) % 2
    eligible = np.random.default_rng(seed).permutation(len(counts)) % 2 == parity
    protected = tuple(focus) + tuple(priority)
    eligible &= ~counts[:, protected].any(axis=1)
    frame = np.repeat(np.arange(len(groups)), [size for _, size in groups])

    def enrich(base, other):
        budget = int(len(base) * fraction)
        if not budget or not other:
            return base
        # Retain a tile from every represented frame. Prefer replacements from
        # the same frame to limit changes to the mixture of flights and sources.
        remaining = np.bincount(frame[base], minlength=len(groups))
        donors = {}
        for idx in rng.permutation(base):
            image = frame[idx]
            if eligible[idx] and remaining[image] > 1:
                donors.setdefault(image, []).append(int(idx))
                remaining[image] -= 1
        if not donors:
            return base
        pools = []
        other = np.asarray(other)
        for label in focus:
            pixels = counts[other, label]
            ids = np.flatnonzero(pixels)
            # Weighted ordering without replacement. Small objects remain eligible.
            keys = rng.exponential(size=len(ids)) / np.sqrt(pixels[ids])
            pools.append(other[ids[np.argsort(keys)]].tolist())
        rng.shuffle(pools)
        # Round robin until a class runs out. A multi-label tile uses one slot.
        ranked = dict.fromkeys(i for row in zip_longest(*pools) for i in row if i is not None)
        budget = min(budget, sum(map(len, donors.values())))
        additions = list(ranked)[:budget]
        removed = set()
        for idx in additions:
            bucket = donors.get(frame[idx])
            if bucket:
                removed.add(bucket.pop())
        spare = [i for bucket in donors.values() for i in bucket]
        rng.shuffle(spare)
        removed.update(spare[:len(additions) - len(removed)])
        return [i for i in base if i not in removed] + additions

    first, second = enrich(halves[0], halves[1]), enrich(halves[1], halves[0])
    logger.info("Class-aware cycle seed %d, %d of %d patches shared between epochs",
                cycle, len(set(first).intersection(second)), len(counts))
    return first, second


def mixed_order(data, selected, seed):
    """Spread a stream of adjacent scene blocks across the columns of each batch."""
    rng = random.Random(seed)
    by_scene = {}
    for idx in selected:
        image = data._samples[idx][0]
        scene = data.scenes.get(image, image)
        by_scene.setdefault(scene, {}).setdefault(image, []).append(idx)
    scenes = list(by_scene.values())
    rng.shuffle(scenes)
    stream = []
    for scene in scenes:
        frames = list(scene.values())
        rng.shuffle(frames)
        for frame in frames:
            rng.shuffle(frame)
            stream.extend(frame)
    # Two slots in a batch are at least floor(N / B) apart in the stream.
    # A scene no larger than that cannot occur twice in the same batch.
    rows, extra = divmod(len(stream), data.batch_size)
    order = [0] * len(stream)
    start = 0
    for column in range(min(data.batch_size, len(stream))):
        end = start + rows + (column < extra)
        order[column::data.batch_size] = stream[start:end]
        start = end
    return order


def _sampling_features(data):
    """Map compact source histograms into the original sampling strata only."""
    rows = data.rows
    histograms = np.asarray(data.h, dtype=np.int64)
    xy = np.asarray(data.xy)
    if (
        histograms.shape != (42160, 25)
        or xy.shape != (42160, 3)
        or data.batch_size != 4
        or len(rows) != 765
        or any(row["split"] != "train" for row in rows)
        or not np.all(histograms.sum(1) == 375000)
    ):
        raise ValueError("Expected 42,160 native 500x750 training tiles, batch size 4")
    frame = xy[:, 0].astype(int)
    if frame.min() != 0 or frame.max() != len(rows) - 1 or (np.diff(frame) < 0).any():
        raise ValueError("Expected contiguous tiles in training frame order")

    source_ids = np.array([SOURCES.index(row["source"]) for row in rows])[frame]
    pool = yaml.safe_load((config_dir(data.root) / POOL_FILE).read_bytes())
    class_ids = {entry[0]: i for i, entry in pool["classes"].items()}
    # The balanced halves and the targeted sampling pass use different class maps.
    focus_counts = np.zeros((len(histograms), 16), dtype=np.int64)
    normal_counts = np.zeros((len(histograms), 23), dtype=np.int64)
    for i, source in enumerate(SOURCES):
        mask = source_ids == i
        for native_id, (_, destination) in pool[source].items():
            key = f"{source[0]}{native_id:02d}"
            if destination is not None:
                normal_counts[mask, class_ids[destination]] += histograms[mask, native_id]
            members = SOURCE_MAP.get(key, [])
            if len(members) == 1:
                focus_counts[mask, members[0]] += histograms[mask, native_id]
            if key == "M07":
                focus_counts[mask, 15] += histograms[mask, native_id]
    return SimpleNamespace(
        frame=frame, rows=rows, gt=focus_counts, sid=source_ids, normal=normal_counts,
        priority=(class_ids["person"], class_ids["vehicle"]),
    )


def sampling_scenes(root, rows):
    # Merge linked training photos. Other datasets already record a flight or sequence.
    links = {row["id"]: row["id"] for row in rows if row["source"] == "DroneImageDataset"}
    with scene_links_path(root).open(newline="") as stream:
        for a, b, *_ in csv.reader(stream):
            if a in links and b in links and links[a] != links[b]:
                left, right = links[a], links[b]
                links = {key: (left if scene == right else scene) for key, scene in links.items()}
    keys = [
        (
            row["source"],
            links[row["id"]] if row["source"] == "DroneImageDataset" else row["group"] or row["id"],
        )
        for row in rows
    ]
    ids = {scene_key: i for i, scene_key in enumerate(sorted(set(keys)))}
    return np.array([ids[key] for key in keys])


def b_plans(data, seed, epochs):
    """Yield epoch indices and a JSON-safe audit. Replay from epoch 1 on resume."""
    if getattr(data, "mix", False):
        from .d10_mix import plans

        yield from plans(data, seed, epochs, mixed_order, data.scene_ids)
        return

    features = _sampling_features(data)
    initial_seed = int(seed)
    frame = features.frame
    counts = features.gt
    size = len(frame)
    assert size == 42160 and len(features.rows) == 765
    frame_size = np.bincount(frame)
    groups = list(zip((frame_size.cumsum() - frame_size).tolist(), frame_size.tolist()))
    frame_scenes = sampling_scenes(data.root, features.rows)
    scene = frame_scenes[frame]
    scene_size = np.bincount(scene)
    sampler = SimpleNamespace(
        _samples=[(int(i),) for i in frame], scenes=dict(enumerate(frame_scenes)), batch_size=4,
    )
    seen = np.zeros(size, np.int16)
    hard = np.asarray(data.hard)
    assert hard.shape == (size, 4)

    # Split positive pixel counts into three density bands. Absent classes get -1.
    thresholds = np.array([np.quantile(values[values > 0], [1 / 3, 2 / 3]) for values in counts.T])
    bins = np.where(
        counts > 0,
        (counts > thresholds[:, 0]).astype(int) + (counts > thresholds[:, 1]),
        -1,
    )
    water = counts[:, 2]
    rock = counts[:, 3]
    eligible = (water == 0) & (rock == 0)

    for epoch in range(1, epochs + 1):
        seed = initial_seed + epoch - 1
        rng = np.random.default_rng(seed)
        if epoch % 2:
            halves = balanced_halves(groups, features.normal, features.priority, seed)
        base = np.asarray(halves[(epoch - 1) % 2], dtype=int)

        # Allocate 80% of the epoch by photo, independent of the class quotas.
        by_frame = np.argsort(frame[base], kind="stable")
        expected = np.bincount(frame[base]) * .8
        portion = np.floor(expected).astype(int)
        delta = 16864 - int(portion.sum())
        portion[
            np.argsort(-(expected - portion + rng.uniform(0, .001, len(expected))))[:delta]
        ] += 1
        assert portion.sum() == 16864
        choices = []
        for index, tiles in enumerate(
            np.split(base[by_frame], np.cumsum(np.bincount(frame[base]))[:-1])
        ):
            # Prefer unseen coordinates when a half is sampled again.
            penalty = (seen[tiles] > 0) if epoch >= 3 else 0
            choices.extend(tiles[np.argsort(penalty + rng.random(len(tiles)))[:portion[index]]])
        normal = np.array(choices)
        selected = np.zeros(size, bool)
        selected[normal] = True
        reason = np.full(size, "", dtype="<U24")
        reason[normal] = "normal"
        frame_hits = np.bincount(frame[normal], minlength=len(features.rows))
        scene_hits = np.bincount(scene[normal], minlength=len(scene_size))
        frame_cap = np.where(frame_size == 64, 48, 23)
        scene_cap = np.minimum(5260, np.ceil(.67 * scene_size + 8).astype(int))

        def take(mask, n, tag, bonus=0):
            # Draw in small waves, penalizing busy scenes and repeated coordinates.
            if n <= 0:
                return
            ids = np.flatnonzero(mask & ~selected)
            if len(ids) < n:
                raise ValueError((epoch, tag, n, len(ids)))
            score = rng.gumbel(size=len(ids)) * .50 - .8 * seen[ids]
            if not np.isscalar(bonus):
                score += bonus[ids]
            while n:
                keep = (
                    (frame_hits[frame[ids]] < frame_cap[frame[ids]])
                    & (scene_hits[scene[ids]] < scene_cap[scene[ids]])
                )
                ids, score = ids[keep], score[keep]
                if len(ids) < n:
                    raise ValueError((epoch, "saturation", tag, len(ids), n))
                ranking = (
                    score
                    - 6 * frame_hits[frame[ids]] / frame_size[frame[ids]]
                    - 6 * scene_hits[scene[ids]] / scene_size[scene[ids]]
                )
                top = np.argsort(-ranking, kind="stable")
                touched = set()
                chosen = []
                for k in top:
                    tile = ids[k]
                    frame_id = frame[tile]
                    scene_id = scene[tile]
                    if frame_id in touched or scene_hits[scene_id] >= scene_cap[scene_id]:
                        continue
                    touched.add(frame_id)
                    frame_hits[frame_id] += 1
                    scene_hits[scene_id] += 1
                    chosen.append(k)
                    if len(chosen) >= min(n, 64):
                        break
                if not chosen:
                    raise ValueError(("no capacity", tag))
                picked = ids[chosen]
                selected[picked] = True
                reason[picked] = tag
                n -= len(chosen)
                ids = np.delete(ids, chosen)
                score = np.delete(score, chosen)

        # Choose 840 rock tiles, half with water. Count ordinary selections first.
        with_water = [(bins[:, 3] == band) & (water > 0) for band in range(3)]
        without_water = [(bins[:, 3] == band) & (water == 0) for band in range(3)]
        total = np.array([280, 280, 280])
        # Move slots between density bands only when needed to keep the 1:1 split.
        dry = np.array([np.count_nonzero(mask & selected) for mask in without_water])
        available = np.array([int(mask.sum()) for mask in with_water])
        while np.minimum(available, total - dry).sum() < 420:
            donor = int(np.argmax(total - dry - available))
            recipient = int(np.argmin(total - dry - available))
            if total[donor] - dry[donor] <= available[donor]:
                raise ValueError("rock context constraints")
            total[donor] -= 1
            total[recipient] += 1
        lower = np.array([
            max(np.count_nonzero(wet_mask & selected), total[band] - int(dry_mask.sum()))
            for band, (wet_mask, dry_mask) in enumerate(zip(with_water, without_water))
        ])
        upper = np.minimum(available, total - dry)
        assert np.all(lower <= upper) and lower.sum() <= 420 <= upper.sum()
        wet = np.clip(np.array([90, 132, 198]), lower, upper)
        while wet.sum() < 420:
            wet[np.argmax(upper - wet)] += 1
        while wet.sum() > 420:
            wet[np.argmax(wet - lower)] -= 1
        assert np.all((wet >= lower) & (wet <= upper))
        for band in range(3):
            for mask, num, tag in [
                (with_water[band], wet[band], "rock+water"),
                (without_water[band], total[band] - wet[band], "rock-dry"),
            ]:
                take(mask, int(num) - np.count_nonzero(selected & mask), tag)

        # Include every MESSI water tile before filling the remaining water quotas.
        messi = (water > 0) & (features.sid == 1)
        target = int(messi.sum())
        take(messi, target - np.count_nonzero(selected & messi), "MESSI-water")
        for band, goal in enumerate([430, 365, 365]):
            mask = bins[:, 2] == band
            take(
                mask & (rock == 0), goal - np.count_nonzero(selected & mask),
                "water", 1.8 * (water <= 37500),
            )

        # Target difficult negatives using exact labels.
        for column, tag in enumerate(
            ["dark-roof", "shadow-candidate", "vehicle", "concrete-candidate"]
        ):
            values = hard[:, column]
            target = eligible & (values > 0)
            threshold = max(1, int(np.quantile(values[target], .65)))
            take(target & (values >= threshold), 120, tag, np.log1p(values) * .5)

        # Keep small positives represented in all three density bands.
        def balance(class_id, quota):
            for band in range(3):
                mask = bins[:, class_id] == band
                need = quota // 3 + int(band < quota % 3) - int(np.count_nonzero(mask & selected))
                take(
                    eligible & mask, min(need, int((eligible & mask & ~selected).sum())),
                    f"class-{class_id}",
                )

        for index, quota in [(8, 59), (10, 750), (12, 490)]:
            balance(index, quota)

        # Divide the remaining slots by pixel frequency with a small boost for rare classes.
        columns = np.array([7, 14, 0, 1, 4, 5, 6, 9, 11, 13, 15])
        weight = (counts[:, columns].sum(0) / 1e8) ** (-.20)
        weight[:2] *= [2.45, 1.40]
        budget = 21080 - int(selected.sum())
        quota = weight / weight.sum() * budget
        amounts = np.floor(quota).astype(int)
        amounts[np.argsort(-(quota - amounts))[:budget - int(amounts.sum())]] += 1
        for index, num in zip(columns, amounts):
            for band in range(3):
                mask = (bins[:, index] == band) & eligible
                take(mask, int(num // 3 + (band < num % 3)), f"class-{index}")

        # Interleave scenes and check coverage before recording the audit.
        aware = np.flatnonzero(selected & (reason != "normal"))
        assert len(normal) == 16864 and len(aware) == 4216
        indices = np.r_[normal, aware]
        rng.shuffle(indices)
        order = np.asarray(mixed_order(sampler, indices.tolist(), seed), np.int32)
        assert len(order) == len(np.unique(order)) == 21080
        assert np.all(np.diff(np.sort(scene[order].reshape(-1, 4), 1), axis=1) > 0)
        assert np.all(data.counts[order].sum(1).reshape(-1, 4).sum(1) > 0)
        assert np.all(selected[messi])
        assert len(np.unique(frame[order])) == 765 and frame_hits.max() <= 48
        assert (
            np.count_nonzero((water > 0) & (rock > 0) & selected)
            == np.count_nonzero((water == 0) & (rock > 0) & selected)
            == 420
        )
        assert np.all([
            (bins[aware, class_id] == band).any() for class_id in range(16) for band in range(3)
        ])
        seen[order] += 1

        def hist(tiles):
            return [
                [int(np.count_nonzero(bins[tiles, class_id] == band)) for band in range(3)]
                for class_id in range(16)
            ]

        audit = dict(
            epoch=epoch, seed=seed, normal=len(normal), pixel_aware=len(aware), unique=len(order),
            batch_size=4, batches=5270, photos=len(np.unique(frame[order])), scenes=len(scene_size),
            min_per_photo=int(frame_hits.min()), max_per_photo=int(frame_hits.max()),
            max_per_scene=int(scene_hits.max()),
            sha256=hashlib.sha256(order.tobytes()).hexdigest(),
            reasons=dict(Counter(reason[aware].tolist())),
            messi_water=int((messi & selected).sum()),
            messi_water_px=int(water[messi & selected].sum()),
            messi_water_photos=int(len(np.unique(frame[messi & selected]))),
            small_water=int(((water > 0) & (water <= 37500) & selected).sum()),
            rock_with_water=420, rock_without_water=420,
            thresholds=thresholds.tolist(),
            normal_density=hist(normal), aware_density=hist(aware), density=hist(order),
            pixels=data.counts[order].sum(0).tolist(),
            union_so_far=int((seen > 0).sum()),
        )
        yield order, audit
