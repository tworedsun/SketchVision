"""Read the audited FS-COCO file paths and SFSD tar offsets."""
from io import BytesIO
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "data"


def read(row, field):
    if row["dataset"] == "fs_coco":
        raw = (ROOT / row[field]).read_bytes()
    else:
        name, offset, size = row[field]
        with (ROOT / "SFSD" / name).open("rb") as source:
            source.seek(offset)
            raw = source.read(size)
        assert len(raw) == size
    with Image.open(BytesIO(raw)) as image:
        if "A" in image.getbands():
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            return background
        return image.convert("RGB")


def pair(row):
    photo, sketch = read(row, "image"), read(row, "sketch")
    if row["rotate_cw"] == 90:
        photo = photo.transpose(Image.Transpose.ROTATE_270)
    return photo, sketch
