from pathlib import Path
from src.data.label_manager import LabelManager
from src.data.mask_encoder import MaskEncoder
from src.data.metadata import load_manifest
from src.training.data_loader import build_dataloaders


def main():

    project_root = Path(__file__).resolve().parent
    dataset_root = project_root / "DroneImageDataset"

    manifest_path = project_root / "metadata/manifest.csv"

    csv_path = (
        dataset_root /
        "Dataset/training_set/gt/semantic/class_dict.csv"
    )

    label_manager = LabelManager(csv_path)
    mask_encoder = MaskEncoder(label_manager.color_to_id)

    samples = load_manifest(manifest_path, dataset_root)

    train_loader, val_loader = build_dataloaders(
        samples=samples,
        mask_encoder=mask_encoder,
        batch_size=2,
        image_size=(512, 768),
        num_workers=0
    )

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    images, masks = next(iter(train_loader))

    print("Images:", images.shape)
    print("Masks:", masks.shape)


if __name__ == "__main__":
    main()