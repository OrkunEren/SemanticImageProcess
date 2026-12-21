import csv

from pathlib import Path

import matplotlib.pyplot as plt


class TrainingHistory:

    def __init__(self):

        self.records: list[dict] = []

    def update(
            self,
            epoch: int,
            train_loss: float,
            val_loss: float,
            val_metrics: dict,
            train_time: float,
            learning_rate: float,
            validation_time: float
    ) -> None:

        record = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "pixel_accuracy": val_metrics["pixel_accuracy"],
            "mean_iou": val_metrics["mean_iou"],
            "train_time": train_time,
            "validation_time": validation_time
        }

        self.records.append(record)

    def save_csv(self, path: Path) -> None:

        if not self.records:
            return

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with path.open(
                "w",
                newline="",
                encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(self.records[0].keys())
            )

            writer.writeheader()
            writer.writerows(self.records)

    def plot(
            self,
            output_dir: Path
    ) -> None:

        if not self.records:
            return

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        epochs = [
            record["epoch"]
            for record in self.records
        ]

        train_losses = [
            record["train_loss"]
            for record in self.records
        ]

        val_losses = [
            record["val_loss"]
            for record in self.records
        ]

        accuracies = [
            record["pixel_accuracy"] * 100
            for record in self.records
        ]

        mean_ious = [
            record["mean_iou"] * 100
            for record in self.records
        ]

        # Loss Graph

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(epochs, train_losses, label="Train Loss")
        ax.plot(epochs, val_losses, label="Validation Loss")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training and Validation Loss")

        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_dir / "loss.png", dpi=150)

        plt.close(fig)

        # Metrics Graph

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(epochs, accuracies, label="Pixel Accuracy")
        ax.plot(epochs, mean_ious, label="Mean IoU")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Segmentation Metrics")

        ax.set_ylim(0, 100)

        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_dir / "metrics.png", dpi=150)

        plt.close(fig)