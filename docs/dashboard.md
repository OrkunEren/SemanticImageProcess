# Training dashboard

Run from the project root with the project virtual environment active.

```powershell
python train.py
python train.py --headless
python -m unittest discover -s tests -p test_dashboard.py
```

The first command opens the desktop window and starts the configured run. Use the second command on a machine without a display. Run one training command at a time. The optional package `nvidia-ml-py` adds utilization and temperature when NVML can identify the CUDA device. An em dash means no reading or no defined class IoU.

## Reading the window

- The two bars track epochs and batches. Epoch progress counts training and validation batches together. Batch counts restart at validation. ETA uses work completed since launch and includes startup time. It can vary significantly during the first epoch.
- Loss cards show running weighted means. Scores come from the most recent validation. The class panel identifies the evaluated epoch. Duration is training plus validation, excluding checkpoint and prediction output.
- Drag panel dividers to resize. The log selector sets a minimum severity. Clear affects only the display. The window retains up to 1,000 messages. The existing console and rotating file handlers continue to use logging.yml.
- Stop training requests an epoch boundary. The current epoch finishes validation and checkpoint writing. Closing the window requests the same stop and waits for final output. A stop before epoch one creates no checkpoint. Completed, stopped and failed runs stay visible unless a close was requested.
- To resume on the same data, set `training.resume_run` to the folder name under `outputs/runs`, leave `training.init_checkpoint` null and increase `training.epochs` above the saved epoch. The worker checks the configuration and dataset fingerprint, restores charts from `last.pt` and shows the last validation scores for each class.
- For a new run on a changed dataset, set `training.resume_run` to null and set `training.init_checkpoint` to the compatible model checkpoint. The new charts start at epoch one. Prepare any external samples before opening the dashboard.

## Implementation

- `train.py` imports the dashboard only at the interactive entry point. Matplotlib uses Agg for plot files. PyTorch workers never create a window.
- `train.py` and `src/evaluation.py` publish scalar running averages and batch counters at most five times per second plus the final batch. No tensor enters the UI.
- `src/config.py` attaches the optional live log handler after configuring the regular handlers.
- `src/dashboard.py` contains the background training thread, live log handler, stop event and two-second device poller. The worker keeps only the latest progress fields under a lock and retains every completed epoch. Short phases such as checkpoint writes can finish between refreshes.
- The Qt event loop refreshes the cards, four PyQtGraph plots, class table and log controls every 125 ms. `requirements.txt` lists PySide6 and pyqtgraph.
