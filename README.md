# UAV Safe Landing Research

The SegFly v4 demo uses a PyTorch U-Net to label each pixel of an aerial photo.
It produces a ten-class semantic mask and a map of possible landing surfaces.

## Run the demo

In PyCharm, select **SegFly Demo** and press **Run**. For the same prediction in a
terminal, activate the project environment and run this from the project root.

```bash
python predict_b.py --batch-size 1 datasets/DroneImageDataset/test/images/004.jpg
```

The console should show `Model: B49_FT09.pt (epoch 9)`. The demo loads
`outputs/checkpoints/B49_FT09.pt` from SegFly v4 fine-tuning, even if training
has continued to a later epoch. Running `train.py` can resume training automatically.

On a fresh checkout, follow the [setup instructions](docs/reference.md#setup).
Weights and images are local files. Place the checkpoint at the path above and
use the sample image or replace its path with your own photo. The script uses
CUDA when available. Add `--cpu` to force CPU inference.

## Show the result

Open the new folder printed after `Saved predictions` under `outputs/predictions/`.

| File | What it shows |
|---|---|
| `preview/004_decision.png` | Green for candidate, red for non-landable, amber for conditional |
| `preview/004_semantic.png` | Ten surface and object classes in colour |
| `semantic/004.png`, `decision/004.png` | Full-resolution numeric IDs for further analysis |
| `prediction.json` | Checkpoint, epoch, label order, device and inference settings |

**A green pixel is a candidate only.** The model estimates surface classes from
one image. It cannot verify slope, clearance or whether a UAV can land safely.

## Project guide

| Task | Where to look |
|---|---|
| Follow a prediction | [predict_b.py](predict_b.py) loads the model and writes the results. [src/b_prediction.py](src/b_prediction.py) combines overlapping tiles. |
| Explain the model | [src/model.py](src/model.py) defines U-Net. [src/d10.py](src/d10.py) groups the ten classes into three landing states. |
| Inspect training | [configs/config.yml](configs/config.yml) holds the settings for [train.py](train.py). [src/sampling.py](src/sampling.py) selects training patches. |
| Prepare data | [prepare_dataset.py](prepare_dataset.py) builds the dataset. [src/dataset.py](src/dataset.py) loads batches. |

- [Training, checkpoint provenance and earlier experiments](docs/reference.md)
- [Training dashboard](docs/dashboard.md)
- [Tests](tests/) run with `python -m unittest discover -s tests` from the project root.

Developed by Orkun Eren Aydın. The sample comes from the
[Semantic Drone Dataset](https://ivc.tugraz.at/tu_ivc_researchproj/semantic-drone-dataset)
by Graz University of Technology. Keep dataset images and predictions local.
