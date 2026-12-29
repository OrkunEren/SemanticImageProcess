# Training dashboard

Review `training.resume_run` in [configs/config.yml](../configs/config.yml) before training.
For the presentation, use the [SegFly demo](../README.md#run-the-demo).
Run the following commands from the project root with the virtual environment active.

```powershell
python train.py
python train.py --headless
python -m unittest discover -s tests -p test_dashboard.py
```

The first command opens the dashboard. A B run with `resume_run` set resumes automatically.
A new B run waits for **Başlat**. The second command starts training immediately without a window.
Run one training command at a time. The optional package `nvidia-ml-py` adds utilization and temperature when NVML can identify the CUDA device. An em dash means no reading or no defined class IoU.

## Reading the window

- The header shows the configured batch size. The two bars track epochs and batches. Epoch progress counts training and validation batches together. Batch counts restart at validation. ETA uses work completed since launch and includes startup time. It can vary significantly during the first epoch.
- Speed is in samples per second. One sample is a patch in patch mode. D16 loss cards average batches. Standard mode uses weighted means. Scores come from the most recent validation. The class panel identifies the evaluated epoch. Duration is training plus validation, excluding checkpoint and prediction output.
- Drag panel dividers to resize. The log selector sets a minimum severity. Clear affects only the display. The window retains up to 1,000 messages. The console and rotating file handlers use [configs/logging.yml](../configs/logging.yml).
- Stop training requests an epoch boundary. The current epoch finishes validation and checkpoint writing. Closing the window requests the same stop and waits for final output. A stop before epoch one creates no checkpoint. Completed, stopped and failed runs stay visible unless a close was requested.
- To resume on the same data, set `training.resume_run` to the folder name under `outputs/runs`, leave `training.init_checkpoint` and `training.resume_checkpoint` null and increase `training.epochs` above the saved epoch. The worker checks the configuration and dataset fingerprint, restores charts from `last.pt` and shows the last validation scores for each class.
- For an external D16 run, select only `training.resume_checkpoint` and increase the total epoch target. The dashboard restores history and loads legacy per-class scores from the matching epoch JSON when available. Only classes present in the exact semantic ground truth count towards D16 mIoU. The rough terrain row is scored separately.
- For a new run on a changed dataset, set `training.resume_run` to null and set `training.init_checkpoint` to the compatible model checkpoint. The new charts start at epoch one. Prepare any external samples before opening the dashboard.

## Implementation

- `train.py` imports the dashboard only at the interactive entry point. Matplotlib uses Agg for plot files. PyTorch workers never create a window.
- `train.py` and `src/evaluation.py` publish scalar running averages and batch counters at most five times per second plus the final batch. No tensor enters the UI.
- `src/config.py` attaches the optional live log handler after configuring the regular handlers.
- `src/dashboard.py` contains the background training thread, live log handler, stop event and two-second device poller. The worker keeps only the latest progress fields under a lock and retains every completed epoch. Short phases such as checkpoint writes can finish between refreshes.
- The Qt event loop refreshes the cards, four PyQtGraph plots, class table and log controls every 125 ms. `requirements.txt` lists PySide6 and pyqtgraph.
