"""Offline verification of the published comparison. Standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import fmean

RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = {
    "ControlNet": ("cn", 5000, 5, "sketch+caption"),
    "T2I-Adapter": ("t2i", 5000, 5, "sketch+caption"),
    "GLR + SCAS Final": ("glr", 30000, 3, "sketch"),
}


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def main():
    spec = json.loads((RESULTS / "test-cases.json").read_text(encoding="utf-8"))
    assert (spec["cfg"], spec["steps"], spec["step"]) == (3, 20, 30000)
    pairs = rows("per-image.csv")
    assert len({r["id"] for r in pairs}) == len(spec["cases"]) == len(pairs) == 966
    for record, case in zip(pairs, spec["cases"]):
        assert (record["id"], record["dataset"], int(record["seed"])) == (
            case["id"], case["dataset"], case["seed"]
        )
    scores = rows("test.csv") + rows("by-dataset.csv")
    assert len(scores) == 9
    for label, key, count in [("All", None, 966), ("FS-COCO", "fs_coco", 500), ("SFSD", "sfsd", 466)]:
        group = [r for r in pairs if key is None or r["dataset"] == key]
        subset = {r["model"]: r for r in scores if r["dataset"] == label}
        assert subset.keys() == MODELS.keys()
        for model, (prefix, step, cfg, inputs) in MODELS.items():
            r = subset[model]
            assert int(r["n"]) == len(group) == count
            assert (int(r["step"]), int(r["cfg"]), r["input"]) == (step, cfg, inputs)
            assert int(r["sampling_steps"]) == 20
            for metric in ["clip_photo", "clip_sketch", "lpips"]:
                actual = fmean(float(row[prefix + "_" + metric]) for row in group)
                assert math.isclose(actual, float(r[metric]), abs_tol=1e-10)
        print(label, count, "samples verified across three models")
    print("IDs, seeds, run settings and 27 paired means checked. FID/KID require image features.")


if __name__ == "__main__":
    main()
