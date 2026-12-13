from pathlib import Path
import h5py
import numpy as np

data_dir = Path("data")
with h5py.File(data_dir / "Galaxy10_DECals_NoDuplicated.h5", "r") as data:
    labels = data["ans"][:].reshape(-1)
    frame = data["images"][11475]
    assert np.all(frame == frame[0, 0]), "Index 11475 is not solid-color in this file."

print(f"Excluding index 11475 (class {labels[11475]}).")
usable = np.flatnonzero(np.arange(len(labels)) != 11475)
rng = np.random.default_rng(42)
splits = {"train": [], "val": [], "test": []}

for class_id in np.unique(labels):
    indices = rng.permutation(usable[labels[usable] == class_id])
    n_val = round(0.15 * len(indices))
    n_test = round(0.15 * len(indices))
    splits["val"].extend(indices[:n_val])
    splits["test"].extend(indices[n_val:n_val + n_test])
    splits["train"].extend(indices[n_val + n_test:])

splits = {name: rng.permutation(indices) for name, indices in splits.items()}

# Sorting all three splits together must recover every usable index exactly once.
combined = np.concatenate(list(splits.values()))
assert np.array_equal(np.sort(combined), usable)

output = data_dir / "galaxy10_splits.npz"
np.savez(output, **splits)
print(f"Saved {output}")
for name, indices in splits.items():
    print(f"{name:5}  {len(indices):5} images  |  class 4: {(labels[indices] == 4).sum()}")
