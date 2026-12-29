"""Validated data and native-resolution sampling for the three-source B run."""
import csv
import hashlib
import io
import json

import numpy as np


VERSION = "d10_b_segfly_v4"
VALIDATION_SHA = "2676dacfe82c448e9e1345b584596f6ea270859a23d009f588db64496bc539a4"


def _verified(path, expected):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Changed B data file: {path}")
    return payload


def metadata(folder):
    return json.loads(_verified(folder / "validation.json", VALIDATION_SHA))


def catalog(folder, names, groups):
    info = metadata(folder)
    if (info["status"] != "passed" or info["dataset"] != VERSION or info["names"] != names
            or info["groups"] != [list(g) for g in groups]):
        raise ValueError("B version or semantic types changed")
    for name in ("mapping.csv", "counts.csv", "hard_boxes.csv", "segfly_sources.csv"):
        _verified(folder / name, info["files"][name])
    raw = _verified(folder / "manifest.csv", info["manifest_sha256"])
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if any(r["source"] not in ("DroneImageDataset", "MESSI", "SegFly") or
           (r["source"] == "SegFly" and (r["split"] != "train" or r["pool"] != "segfly"))
           for r in rows):
        raise ValueError("Unexpected source or split for the SegFly mixture")
    return info, rows


def indexed_samples(data, folder, manifest_hash):
    info = metadata(folder)
    payload = _verified(folder / "patch_index.npz", info["files"]["patch_index.npz"])
    with np.load(io.BytesIO(payload), allow_pickle=False) as ar:
        xy, bucket, counts = ar["xy"], ar["bucket"], ar["counts"].astype(np.int64)
        if str(ar["manifest"]) != manifest_hash or not np.array_equal(xy[bucket != 2], data.xy):
            raise ValueError("B grid changed or index belongs to a different dataset")
    data.xy, data.bucket, data.counts = xy, bucket, counts
    # Use the ordinary native grid for class weights. Shifted hard crops repeat
    # a few reviewed pixels and must not inflate the underlying class counts.
    data.weight_counts = counts[bucket != 2].sum(0)
    if not data.weight_counts.all():
        raise ValueError("Missing B class")
    paths = [(data.root / "datasets" / r["photo"], data.root / "datasets" / r["mask"])
             for r in data.rows]
    return [(*paths[i], int(y), int(x)) for i, y, x in xy]


def _rank(keys):
    """Zero-based occurrence number in the current order, within each key."""
    seq = np.arange(len(keys))
    order = np.argsort(keys, kind="stable")
    counts = np.bincount(keys)
    starts = counts.cumsum() - counts
    rank = np.empty_like(seq)
    rank[order] = seq - starts[keys[order]]
    return rank


def plans(data, seed, epochs, mixed_order, scenes):
    """Return native sample indices and an audit. Replay epochs in order on resume."""
    names = ("base", "segfly", "hard")
    targets = (12648, 6324, 2108)
    batches = sum(targets) // 4
    # Preserve B's 80/20 split across the whole epoch. Every reviewed crop
    # targets a corrected pixel region. Share the remaining focus quota 2:1.
    focus_total = round(sum(targets) * .20)
    remaining = focus_total - targets[2]
    base_focus = round(remaining * targets[0] / sum(targets[:2]))
    quotas = (base_focus, remaining - base_focus)
    frame = np.asarray(data.xy)[:, 0].astype(np.intp)
    buckets = np.asarray(data.bucket)
    counts = np.asarray(data.counts, dtype=np.int64)
    nframes = len(data.rows)
    if scenes is None:
        scenes = [(r["source"], r.get("group") or r["id"]) for r in data.rows]
    if len(scenes) != nframes or data.batch_size != 4:
        raise ValueError("B mix requires one scene ID per frame and batch size four")
    ids = {}
    scene = np.array([ids.setdefault(s, len(ids)) for s in scenes])[frame]
    active = np.flatnonzero(buckets != 255)
    expected = np.array([names.index(r["pool"]) for r in data.rows])
    if (counts.shape != (len(frame), 10) or buckets.shape != frame.shape
            or not np.array_equal(buckets[active], expected[frame[active]])
            or np.any(counts[active].sum(axis=1) <= 0)):
        raise ValueError("Invalid bucket or empty target in the active B patch index")
    capacity = np.bincount(frame[active], minlength=nframes)
    if not capacity.all() or (expected == 2).sum() != 4:
        raise ValueError("Every frame needs active patches, with four corrected frames")
    pools = [np.flatnonzero(buckets == p) for p in range(3)]
    if any(len(pool) < target for pool, target in zip(pools, targets)):
        raise ValueError("Insufficient distinct eligible patches for the 60/30/10 mix")

    # Emphasize small/rare targets without giving an unlimited bonus to single pixels.
    # Order: living being, bicycle, pole, water, conditional surface, obstacle, vehicle.
    bonus = np.zeros(len(frame))
    for pool in pools[:2]:
        x = counts[pool][:, [1, 3, 7, 8, 9, 6, 2]]
        freq = np.maximum(1, np.count_nonzero(x, axis=0))
        priority = np.array([2.0, 2.0, 1.8, 1.8, 1.5, 1.2, 1.0])
        rarity = np.minimum(10, np.sqrt(len(pool) / freq))
        mass = (np.minimum(x, 37500) / 37500.) ** .2
        bonus[pool] = np.log1p((mass * (priority * rarity)).sum(axis=1))

    seen = np.zeros(len(frame), np.int32)
    for epoch in range(1, epochs+1):
        epoch_seed = int(seed) + epoch - 1
        rng = np.random.default_rng(epoch_seed)
        # All four corrected frames contribute equally. Cycle every valid offset
        # once per four epochs when each has exactly 2,108 shifted crops.
        hard = pools[2]
        ordered = hard[np.argsort(seen[hard] + rng.random(len(hard)))]
        hard = ordered[_rank(frame[ordered]) < 527]
        if len(hard) != targets[2]:
            raise ValueError("Each of four corrected frames needs 527 distinct crops")
        space = batches - np.bincount(scene[hard], minlength=len(ids))
        if (space < 0).any():
            raise ValueError("Too many corrected tiles from a single scene")

        def take(ranked, quota):
            # A block of at most 5,270 items cannot occupy two slots of one
            # batch after the original column-wise mixed_order interleave.
            eligible = _rank(scene[ranked]) < space[scene[ranked]]
            result = ranked[eligible][:quota]
            if len(result) != quota:
                raise ValueError("Scene capacity too small for requested B mix")
            space[:] -= np.bincount(scene[result], minlength=len(space))
            return result

        parts = [hard]
        normal, aware = [], []
        for pool, budget, quota in zip(pools[:2], targets[:2], quotas):
            # Ordinary coverage rotates least-used coordinates first. One
            # guaranteed tile per photo, then proportional to its grid size.
            order = pool[np.argsort(seen[pool] + rng.random(len(pool)))]
            rank = _rank(frame[order])
            fraction = (rank + rng.random(len(order))) / capacity[frame[order]]
            fraction[rank == 0] = -1
            plain = take(order[np.argsort(fraction)], budget - quota)
            rest = np.setdiff1d(pool, plain, assume_unique=True)
            score = 2.0 * bonus[rest] - .75 * seen[rest] + rng.gumbel(size=len(rest))
            focus = take(rest[np.argsort(-score)], quota)
            parts.extend((plain, focus))
            normal.append(len(plain))
            aware.append(len(focus))

        aware.append(len(hard))
        if sum(aware) != focus_total or sum(normal) != sum(targets) - focus_total:
            raise ValueError("B ordinary and pixel-aware sampling quotas changed")
        selected = np.concatenate(parts)
        rng.shuffle(selected)
        order = np.asarray(mixed_order(data, selected.tolist(), epoch_seed), dtype=np.int32)
        hits = np.bincount(frame[order], minlength=nframes)
        scene_hits = np.bincount(scene[order], minlength=len(space))
        mix = np.bincount(buckets[order], minlength=3)
        if (tuple(mix) != targets or not hits.all() or np.unique(order).size != sum(targets)
                or np.any(np.diff(np.sort(scene[order].reshape(-1, 4), axis=1), axis=1) == 0)):
            raise ValueError("B mix violated a pool, frame, uniqueness or batch-scene constraint")
        seen[order] += 1
        yield order, dict(
            epoch=epoch, seed=epoch_seed, normal=sum(normal), pixel_aware=sum(aware),
            hard=len(hard), mix=dict(zip(names, mix.tolist())),
            normal_by_pool=dict(zip(names[:2], normal)), aware_by_pool=dict(zip(names, aware)),
            unique=int(len(order)), batches=batches, batch_size=4, photos=int(len(hits)),
            scenes=len(scene_hits), min_per_photo=int(hits.min()), max_per_photo=int(hits.max()),
            max_per_scene=int(scene_hits.max()), pixels=counts[order].sum(0).tolist(),
            sha256=hashlib.sha256(order.tobytes()).hexdigest(), union_so_far=int(np.count_nonzero(seen)))
