"""Run with Python 3 and NumPy after extracting the ZIP."""
from pathlib import Path
import csv
import numpy as np

folder = Path(__file__).resolve().parent
with (folder / "frames.csv").open() as f:
    frames = list(csv.DictReader(f))
with np.load(folder / "hanoi.npz") as data:
    aod, cloud = data["aod"], data["cloud"]
with np.load(folder / "outside.npz") as data:
    patches, masks = data["patch"], data["mask"]
    targets, donors = data["patch_index"], data["mask_index"]

assert aod.shape == cloud.shape == (len(frames), 200, 200)
assert len(patches) == len(targets) and len(masks) == len(donors)
print(len(set(f["source"] for f in frames)), "daily tiles,", len(frames), "overpasses")
print(len(patches), "reference patches,", len(masks), "donor masks")

# One development example only. Choose a donor from a different day.
reference = patches[0]
date = frames[targets[0, 0]]["utc"][:10]
j = next(k for k, (i, _, _) in enumerate(donors) if frames[i]["utc"][:10] != date)
valid = np.isfinite(reference)
visible = valid & ~masks[j]
score_here = valid & masks[j]
model_input = np.where(visible, reference, np.nan)
assert np.isnan(model_input[score_here]).all()
print(visible.sum(), "visible pixels,", score_here.sum(), "withheld for scoring")
