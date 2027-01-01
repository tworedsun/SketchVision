from pathlib import Path
from sketchvision import STYLE
from sketchvision.vision import pix, extract, load_clip

SD = "weights/sd15"


def vision():
    return load_clip(Path("weights/clip"))
