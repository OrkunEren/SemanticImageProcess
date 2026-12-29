"""Small offline source masks, no optimization or network access."""
import csv
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import yaml

from src.config import CONFIG_PATH, load_config, validate_resume_config
from src.data_io import global_labels
from src.label_pool import load_global, prepare_global


class PoolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.d = root / 'datasets'
        for name in ('class_dict.csv', 'label_pool.yml'):
            shutil.copyfile(CONFIG_PATH.parent / name, root / name)
        conf = yaml.safe_load((root / 'label_pool.yml').read_text(encoding='utf8'))
        for source in ('DroneImageDataset', 'MESSI', 'UAVid'):
            (self.d / source / 'metadata').mkdir(parents=True)
        shutil.copyfile(root / 'class_dict.csv', self.d / 'DroneImageDataset/metadata/class_dict.csv')
        self.palette = [n for i in range(16) for n in (i, 0, 0)]
        rows = [f'{i},{r[0]},{i},0,0' for i, r in conf['MESSI'].items()]
        (self.d / 'MESSI/metadata/classes.csv').write_text('id,name,r,g,b\n'+'\n'.join(rows))
        (self.d / 'UAVid/metadata/id2label.json').write_text(
            json.dumps({i: r[0] for i, r in conf['UAVid'].items()}))
        self.rows = []

    def add(self, source, ids, split='train', review=False):
        key = str(len(self.rows))
        f = self.d / source / split
        for name in ('images','masks'):
            (f / name).mkdir(parents=True, exist_ok=True)
        p, q = [f / name / (key + '.png') for name in ('images','masks')]
        Image.new('RGB', (len(ids), 1)).save(p)
        im = Image.fromarray(np.uint8([ids]))
        if source == 'MESSI':
            im.putpalette(self.palette)
        if source == 'DroneImageDataset':
            im = Image.fromarray(np.uint8([[global_labels(self.root).labels[i].color for i in ids]]))
        im.save(q)
        r = dict(id=key,source=source,split=split,photo=p.relative_to(self.d).as_posix(),
                 mask=q.relative_to(self.d).as_posix(),mask_sha256=hashlib.sha256(q.read_bytes()).hexdigest(),
                 width=len(ids),height=1,pilot_key=key if review else '')
        self.rows.append(r)
        with (self.d / 'pairs.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(r))
            writer.writeheader()
            writer.writerows(self.rows)
        return r

    def test_existing_snapshot_survives_settings_move(self):
        self.add('DroneImageDataset', [3, 15])
        self.add('UAVid', [1, 7], 'validation')
        self.add('MESSI', [2], 'test')
        out = prepare_global(self.root)
        before = (out / 'summary.json').read_bytes()
        settings = self.root / 'configs'
        settings.mkdir()
        for name in ('class_dict.csv', 'label_pool.yml'):
            (self.root / name).rename(settings / name)

        self.assertEqual(prepare_global(self.root), out)
        self.assertEqual((out / 'summary.json').read_bytes(), before)
        labels, _, _ = load_global(self.root)
        labels.check_snapshot(out)

    def test_three_formats_and_no_split_leak(self):
        self.add('DroneImageDataset', [9, 10, 11, 12, 15, 17, 3])
        self.add('MESSI', [0, 2, 5, 13, 11, 12, 1])
        self.add('UAVid', [0, 1, 6, 3, 7, 4, 255], 'validation')
        self.add('UAVid', [2], 'test')
        self.add('MESSI', [2], 'reserve')
        out = prepare_global(self.root)
        self.assertEqual(prepare_global(self.root), out)
        labels, samples, groups = load_global(self.root)
        self.assertEqual(labels.num_classes, 23)
        self.assertEqual(labels.labels[0].name, 'paved-area')
        self.assertEqual(labels.labels[22].name, 'low-vegetation')
        self.assertEqual(labels.name_to_id['building'], 7)
        self.assertEqual(labels.name_to_id['vehicle'], 11)
        self.assertEqual(groups, {18: (3, 5, 1), 19: (2, 1, 3), 22: (6, 2), 21: (0,)})
        with self.assertRaisesRegex(ValueError, 'Checkpoint class names'):
            labels.check_snapshot(self.root)
        self.assertEqual({k: len(v) for k,v in samples.items()}, {'train':2,'validation':1,'test':1})
        for r, expected in zip(self.rows,[[7,7,7,7,9,11,2],[255,7,9,11,0,6,12],
                                         [16,7,9,11,11,13,255],[0],[7]], strict=True):
            with Image.open(out / r['mask']) as m:
                self.assertEqual(m.mode,'L')
                self.assertEqual(list(np.array(m)[0]), expected)
        (out / self.rows[0]['mask']).write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'Global mask changed'):
            load_global(self.root)

    def test_review_does_not_hide_buildings(self):
        r = self.add('UAVid', [1, 3, 7, 6, 6], review=True)
        review = self.root / 'external_data/example/masks/sample.png'
        review.parent.mkdir(parents=True)
        Image.fromarray(np.uint8([[255,17,255,15,255]])).save(review)
        (self.d / 'review_50.csv').write_text(
            f"key,photo,mask,prior_mask\n0,{r['photo']},{r['mask']},../external_data/example/masks/sample.png\n")
        result = prepare_global(self.root)
        with Image.open(result / r['mask']) as im:
            self.assertEqual(list(np.array(im)[0]), [7,11,11,9,255])

    def test_every_native_id_and_void(self):
        expected = {
            'DroneImageDataset': [255,0,1,2,3,4,5,4,6,7,7,7,7,8,8,9,10,11,12,13,13,14,15,255],
            'MESSI': [255,12,7,8,16,9,17,18,7,19,20,0,6,11,21,4],
            'UAVid': [16,7,0,11,13,22,9,11],
        }
        for source, targets in expected.items():
            self.add(source, list(range(len(targets))))
        out = prepare_global(self.root)
        for row in self.rows:
            with Image.open(out / row['mask']) as mask:
                self.assertEqual(np.asarray(mask)[0].tolist(), expected[row['source']])
        self.assertEqual(set.union(*(set(ids) for ids in expected.values())), set(range(23)) | {255})

    def test_global_loader_supervises_zero_and_ignores_only_255(self):
        from train import _prepare_data
        self.add('DroneImageDataset', [0,1,23,15])
        self.add('UAVid', [2,5,6,255], 'validation')
        prepare_global(self.root)
        labels, samples, _ = load_global(self.root)
        cfg = load_config(CONFIG_PATH)
        cfg['training'].update(dataset_mode='global', taxonomy='standard', num_workers=0, batch_size=1,
                               input_mode='patch', patch_size=[1,4], augmentation=False)
        train, val, weights, _ = _prepare_data(self.root, cfg, labels, samples)
        self.assertEqual(train.dataset[0][1].tolist(), [[255,0,255,9]])
        self.assertEqual(val.dataset[0][1].tolist(), [[0,22,9,255]])
        self.assertEqual(train.dataset.counts[0], 1)
        self.assertEqual(len(weights), 23)

    def test_class_aware_config(self):
        from src.config import sampling_ids
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8"))
        path = self.root / "config.yml"
        settings = config["training"]
        # These standard/legacy settings cannot inherit the current B-only sampler.
        settings.update(taxonomy="standard", init_checkpoint=None, patch_sampling=True,
                        class_aware_fraction=0.1, sampling_classes=["paved-area"])
        ids = {"paved-area": 0, "soft-terrain": 19}
        self.assertEqual(sampling_ids(settings, ids), (0,))
        for name in ("typo", "soft-terrain"):
            with self.assertRaisesRegex(ValueError, "sampling_classes"):
                sampling_ids(dict(settings, sampling_classes=[name]), ids, (19,))
        for field, values in (("class_aware_fraction", [True, -0.1, 1.1, "0.1", float("nan")]),
                              ("sampling_classes", [[], "dog", ["dog", "dog"], [1], [""]])):
            for invalid in values:
                with self.subTest(field=field, invalid=invalid):
                    path.write_text(yaml.safe_dump(dict(config, training=dict(settings, **{field: invalid}))),
                                    encoding="utf8")
                    with self.assertRaisesRegex(ValueError, field):
                        load_config(path)
        old = dict(settings)
        old.pop("class_aware_fraction")
        old.pop("sampling_classes")
        path.write_text(yaml.safe_dump(dict(config, training=old)), encoding="utf8")
        previous = load_config(path)["training"]
        self.assertEqual(sampling_ids(previous, ids), ())
        validate_resume_config(previous, dict(previous, class_aware_fraction=0.1, sampling_classes=["dog"]))

    def test_unknown_global_target_aborts(self):
        self.add('UAVid', [2])
        path = self.root / 'label_pool.yml'
        path.write_text(path.read_text().replace('[Road, paved-area]', '[Road, typo]'))
        with self.assertRaisesRegex(ValueError, 'unknown target'):
            prepare_global(self.root)
        self.assertFalse((self.d / 'global').exists())

    def test_invalid_source_aborts_without_publishing(self):
        r = self.add('UAVid', [1, 99, 7])
        with self.assertRaisesRegex(ValueError, 'unrecognized source ID'):
            prepare_global(self.root)
        self.assertFalse((self.d / 'global').exists())
        (self.d / r['mask']).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Source mask changed'):
            prepare_global(self.root)

    def test_legacy_config_cannot_resume_into_global_mode(self):
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding='utf8'))
        config['training'].pop('taxonomy', None)
        config['training'].pop('dataset_mode', None)
        config['training'].pop('patch_sampling', None)
        f = self.root / 'config.yml'
        f.write_text(yaml.safe_dump(config))
        previous = load_config(f)['training']
        self.assertEqual(previous['dataset_mode'], 'legacy')
        with self.assertRaisesRegex(ValueError, 'dataset_mode'):
            validate_resume_config(previous,dict(previous,dataset_mode='global'))
        config['training']['dataset_mode']='global'
        config['huggingface']['enabled']=True
        f.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, 'overlay'):
            load_config(f)

    def test_sampling_configuration_and_old_snapshots(self):
        cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding='utf8'))
        train = cfg['training']
        train.update(taxonomy='standard', init_checkpoint=None,
                     dataset_mode='global', input_mode='patch', patch_sampling=True)
        cfg['huggingface']['enabled'] = False
        f = self.root / 'config.yml'

        def normalized():
            f.write_text(yaml.safe_dump(cfg))
            return load_config(f)['training']

        current = normalized()
        self.assertTrue(current['patch_sampling'])
        train.pop('patch_sampling')
        old = normalized()
        self.assertFalse(old['patch_sampling'])
        with self.assertRaisesRegex(ValueError, 'patch_sampling'):
            validate_resume_config(old, current)
        for invalid in ('false', 1, {}, None):
            train['patch_sampling'] = invalid
            with self.assertRaisesRegex(ValueError, 'patch_sampling'):
                normalized()
        for mode, kind in [('legacy', 'patch'), ('global', 'resize')]:
            train.update(dataset_mode=mode, input_mode=kind, patch_sampling=True)
            with self.assertRaisesRegex(ValueError, 'patch_sampling'):
                normalized()
