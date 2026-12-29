"""CPU checks for the B prediction grid, probability blending and saved panels."""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.b_prediction import predict_b_image, _windows
from src.d10 import GROUPS
from src.dataset import offsets
from src.evaluation import BPreviews


class TileNet(torch.nn.Module):
    """Different class evidence on every tile, including at image borders."""
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.samples = 0

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Expected eval and inference mode")
        self.calls += 1
        self.samples += len(x)
        n, _, h, w = x.shape
        z = x.new_full((n, 10, h, w), -2.)
        z[:, 0] = x[:, 0] * 3.4
        z[:, 1] = x[:, 1, :1, :1] * 4
        z[:, 2] = x[:, 2, -1:, -1:] * 4
        z[:, 4] = x[:, 0, :1, -1:] * 3.7
        z[:, 9] = x[:, 2] * 3
        return z


def reference(rgb, patch_size):
    """Independent full-canvas reference with explicit normalisation in float64."""
    h, w = patch_size
    H, W = rgb.shape[:2]
    out = np.zeros((H, W, 10))
    den = np.zeros((H, W, 1))
    model = TileNet().eval()

    def starts(length, size):
        return sorted(set(range(0, length-size+1, size//2)) | {length-size})

    def axis(n, i, size):
        weights = .5 - .5 * np.cos(2*np.pi*(np.arange(n)+.5)/n)
        if i == 0:
            weights[:n//2] = 1.
        if i+n == size:
            weights[n//2:] = 1.
        return weights

    with torch.no_grad():
        for y in starts(H, h):
            for x in starts(W, w):
                roi = np.s_[y:y+h, x:x+w]
                t = torch.from_numpy(rgb[roi]).permute(2, 0, 1).float()[None] / 255.
                p = model(t).softmax(1)[0].permute(1, 2, 0).numpy()
                win = np.outer(axis(h, y, H), axis(w, x, W))[:, :, None]
                out[roi] += p * win
                den[roi] += win
    assert (den > 0).all()
    out /= den
    states = np.stack([out[..., g].sum(-1) for g in GROUPS], axis=2)
    return out.argmax(-1), states.argmax(-1), model.samples


class HannTests(unittest.TestCase):
    device = torch.device('cpu')

    def test_cli_defaults_to_ft09_and_allows_one_off_override(self):
        import predict_b
        root = Path(predict_b.__file__).resolve().parent
        default = root / "outputs/checkpoints/B49_FT09.pt"
        with patch("predict_b.predict_files") as run:
            predict_b.main(["--cpu", "--output", "out", "one.jpg"])
            run.assert_called_once_with(default, [Path("one.jpg")], Path("out"),
                                        device=self.device, batch_size=4)
            predict_b.main(["--cpu", "--checkpoint", "other.pt", "two.jpg"])
            self.assertEqual(run.call_args.args[0], Path("other.pt"))
            predict_b.main(["--cpu", "one.jpg"])
            self.assertEqual(run.call_args.args[0], default)

    def test_python_defaults_to_ft09_and_saves_model_identity(self):
        import predict_b
        with TemporaryDirectory() as folder:
            path = Path(folder) / "image.png"
            Image.new("RGB", (4, 3)).save(path)
            ids = np.zeros((3, 4), dtype=np.uint8)
            with patch("predict_b.PROJECT_ROOT", Path(folder)), \
                    patch("predict_b.build_model", return_value=TileNet()), \
                    patch("predict_b.d10.initial_weights", return_value=9) as load, \
                    patch("predict_b.predict_b_image", return_value=(ids, ids)):
                predict_b.predict_files(images=[path], device=self.device)
            self.assertEqual(load.call_args.args[0], predict_b.DEFAULT_CHECKPOINT)
            manifest, = Path(folder).glob("outputs/predictions/*/prediction.json")
            info = json.loads(manifest.read_bytes())
            self.assertEqual((Path(info["checkpoint"]), info["epoch"]), (predict_b.DEFAULT_CHECKPOINT, 9))

    def test_native_grid_and_full_edge_coverage(self):
        self.assertEqual(offsets(3000, 500), list(range(0, 3000, 500)))
        self.assertEqual(offsets(4000, 750), [0, 750, 1500, 2250, 3000, 3250])
        for length, size in [(5472, 750), (3648, 500), (3000, 500), (4000, 750), (500, 500)]:
            starts = offsets(length, size, stride=size//2)
            self.assertEqual((starts[0], starts[-1]), (0, length-size))
            self.assertEqual(starts, sorted(set(starts)))
            self.assertTrue(all(0 < b-a <= size//2 for a, b in zip(starts, starts[1:])))
        for stride in (0, -1, 751):
            with self.assertRaises(ValueError):
                offsets(4000, 750, stride=stride)
        win = _windows(750, self.device)
        centre = win[False, False]
        torch.testing.assert_close(centre[:375] + centre[375:], torch.ones(375))
        self.assertGreater(centre.min().item(), 0)
        self.assertTrue((win[True, True] == 1).all())
        self.assertTrue((win[False, True][375:] == 1).all())
        self.assertTrue((win[True, False][:375] == 1).all())

    def test_reference_with_irregular_last_offsets_and_partial_batches(self):
        for shape in [(8, 12), (11, 15), (21, 32), (24, 48), (8, 49), (43, 12)]:
            rgb = np.random.default_rng(49).integers(0, 256, (*shape, 3), np.uint8)
            sem, dec, count = reference(rgb, (8, 12))
            for n in (1, 4, 10):
                model = TileNet()
                actual = predict_b_image(model, rgb, self.device, patch_size=(8, 12), batch_size=n)
                self.assertEqual(model.samples, count)
                for expected, result in zip((sem, dec), actual):
                    self.assertEqual(result.dtype, np.uint8)
                    np.testing.assert_array_equal(result, expected)

    def test_small_rgb_is_padded_and_cropped_and_grouping_is_probabilistic(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                self.image = x.numpy()
                prob = torch.tensor([.35, .24, .23, .01, .03, .03, .03, .02, .02, .04])
                return prob.log()[None, :, None, None].expand(len(x), 10, *x.shape[-2:])

        model = Model()
        rgb = np.array([[[80, 255, 0], [160, 16, 32]]], np.uint8)
        sem, dec = predict_b_image(model, rgb, self.device, patch_size=(4, 6))
        np.testing.assert_allclose(model.image[0, :, -1, -1], rgb[0, -1] / 255.)
        np.testing.assert_array_equal(sem, [[0, 0]])
        np.testing.assert_array_equal(dec, [[1, 1]])

    def test_bad_input_cancel_and_nan(self):
        img = np.zeros((4, 6, 3), np.uint8)
        with self.assertRaises(ValueError):
            predict_b_image(TileNet(), img.astype('float32'), self.device)
        with self.assertRaises(ValueError):
            predict_b_image(TileNet(), img, self.device, patch_size=(5, 6))
        with self.assertRaises(InterruptedError):
            predict_b_image(TileNet(), img, self.device, patch_size=(4, 6),
                            stop=SimpleNamespace(is_set=lambda: True))
        class BadModel(torch.nn.Module):
            def forward(self, x):
                return x.new_full((len(x), 10, 4, 6), float('nan'))

        with self.assertRaises(ValueError):
            predict_b_image(BadModel(), img, self.device, patch_size=(4, 6))

    def test_native_png_output_and_no_overwrite(self):
        import predict_b
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'kıyı.png'
            out = path.parent / 'job'
            original = np.full((5, 7, 3), [12, 19, 254], np.uint8)
            Image.fromarray(original).save(path)
            sem = np.arange(35, dtype=np.uint8).reshape(5, 7) % 10
            dec = sem % 3
            with patch('predict_b.build_model', return_value=TileNet()), \
                    patch('predict_b.d10.initial_weights', return_value=2), \
                    patch('predict_b.predict_b_image', return_value=(sem, dec)) as predict:
                predict_b.predict_files(path, [path], out, device=self.device)
                np.testing.assert_array_equal(predict.call_args.args[1], original)
                with self.assertRaises(FileExistsError):
                    predict_b.predict_files(path, [path], out, device=self.device)
            info = json.loads((out / 'prediction.json').read_bytes())
            self.assertEqual((info['epoch'], info['stride']), (2, [250, 375]))
            for group, ids, palette in [('semantic', sem, BPreviews.colors),
                                        ('decision', dec, BPreviews.decision_colors)]:
                with Image.open(out / group / path.name) as raw:
                    self.assertEqual(raw.mode, 'L')
                    np.testing.assert_array_equal(raw, ids)
                with Image.open(out / 'preview' / f'{path.stem}_{group}.png') as color:
                    self.assertEqual(color.mode, 'P')
                    np.testing.assert_array_equal(color, ids)
                    np.testing.assert_array_equal(color.convert('RGB'), palette[ids])

    def test_predictions_recompute_only_selected_photos(self):
        row = dict(photo='frame.png', source='MESSI', split='validation', id='one')
        gt = np.zeros((12, 18), np.uint8)
        gt[4, 5] = 255
        bgr = np.full((12, 18, 3), [23, 89, 137], np.uint8)
        with TemporaryDirectory() as folder:
            ds = SimpleNamespace(root=Path(folder), size=(8, 12), batch_size=4,
                                 read_frame=lambda j: (bgr, gt), rows=[row, row])
            previews = BPreviews(ds, Path(folder)/'panels', 1, 2)
            progress = []
            model = TileNet()
            with patch('src.evaluation.save_comparison') as save:
                save.side_effect = lambda *args, **kw: args[3].touch()
                previews.predict(model, self.device, progress=lambda *x: progress.append(x))
            self.assertEqual(model.samples, 4)
            self.assertEqual(progress, [(1, 1)])
            sem, dec = save.call_args_list
            self.assertIn('Hann', sem.kwargs['caption'])
            np.testing.assert_array_equal(sem.args[0][0, 0], [137, 89, 23])
            np.testing.assert_array_equal(dec.args[1][4, 5], [0, 0, 0])
            self.assertEqual(sem.args[2].shape, (12, 18, 3))

    def test_final_comparison_keeps_benchmark_separate_from_hann(self):
        import train

        def dataset(root, split):
            ds = TensorDataset(torch.zeros(4, 3, 8, 12), torch.zeros(4, 8, 12).long())
            ds.root, ds.size, ds.batch_size = root, (8, 12), 4
            ds.xy = np.array([[0, y, x] for y in (0, 8) for x in (0, 12)])
            counts = {f'c{i}': '0' for i in (*range(10), 255)}
            ds.rows = [dict(counts, height=16, width=24, c0='384', split=split,
                            source='MESSI', photo='one.jpg', id='one')]
            ds.read_frame = lambda i: (np.zeros((16, 24, 3), np.uint8), np.zeros((16, 24), np.uint8))
            return ds

        with TemporaryDirectory() as folder:
            root = Path(folder)
            loader = DataLoader(dataset(root, 'validation'), batch_size=4)
            cfg = dict(batch_size=4, num_workers=0, prediction_samples=1)
            state = dict(epoch=2, fingerprint='same')
            model = TileNet()
            with patch('train.b_dataset', return_value=(dataset(root, 'test'), 'same')), \
                    patch('train.d10.check_baseline', return_value=root / 'B44.pt'), \
                    patch('train.load_checkpoint', return_value=state), \
                    patch('src.evaluation.save_comparison') as save:
                save.side_effect = lambda *args, **kwargs: args[3].touch()
                result = train._compare_b(root, root, model, loader, cfg, self.device, None, None)
            self.assertEqual(result, 'Completed')
            # Four scoring passes of four tiles, two Hann passes of nine tiles.
            self.assertEqual(model.samples, 4 * 4 + 2 * 9)
            self.assertEqual(save.call_count, 4)
            self.assertTrue(all('Hann' in call.kwargs['caption'] for call in save.call_args_list))
            scores = json.loads((root / 'comparison.json').read_bytes())
            for split in ('validation', 'test'):
                self.assertEqual(scores[split]['B44'], scores[split]['Yeni B'])
                self.assertEqual(scores[split]['Yeni B']['valid_pixels'], 16 * 24)
