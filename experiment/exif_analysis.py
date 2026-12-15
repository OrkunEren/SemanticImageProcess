from PIL import Image, ExifTags
from pathlib import Path

project_root = Path(__file__).resolve().parent
dataset_root = project_root / "../DroneImageDataset/Dataset/training_set/images/000.jpg"
print(
    dataset_root
)

image_path = dataset_root
with Image.open(image_path) as image:
    exif = image.getexif()

    exif_ifd = exif.get_ifd(34665)

    for tag_id, value in exif_ifd.items():
        tag_name = ExifTags.TAGS.get(tag_id, tag_id)

        print(f"{tag_id} | {tag_name}: {value}")