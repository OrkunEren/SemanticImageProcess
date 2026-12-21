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
- To resume, set training.resume_run to the folder name under outputs/runs and increase training.epochs above the saved epoch. Existing configuration and fingerprint checks apply. The worker restores charts from last.pt and uses the last validation scores for the class panel.

## Implementation

- train.py selects the UI only at the guarded entry point and supplies metadata, lifecycle events and existing history records. Matplotlib uses Agg for plot files. PyTorch workers never create a window.
- src/training/trainer.py and validator.py publish the existing scalar running averages and batch counters at most five times per second plus the final batch. No tensor enters the UI.
- src/logging_config.py attaches the optional handler after dictionary configuration. src/ui/training_worker.py contains that handler, a background training thread, a stop event and an independent two-second device poller. Transient fields are coalesced under a lock so an overloaded window skips stale samples. Short phases such as checkpoint writes may be faster than a refresh. Epoch records remain available for charts.
- src/ui/dashboard.py owns the Qt event loop, cards, split panes and lifecycle controls. src/ui/panels.py owns the four persistent PyQtGraph plots, the class table and log controls. The UI polls at 125 ms intervals. Rendering uses CPU-side scalars only.
- requirements.txt lists PySide6 and pyqtgraph. The optional NVML package is documented separately. No GUI package is imported by the training engine.
