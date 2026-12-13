import hashlib
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

path = Path("data/Galaxy10_DECals_NoDuplicated.h5")
rng = np.random.default_rng(42)

with h5py.File(path, "r") as data:
    images = data["images"]
    labels = data["ans"][:].reshape(-1)
    classes = np.unique(labels)

    print("Class IDs:", classes.tolist())
    print("Class 9 count:", int((labels == 9).sum()))

    seen = {}
    solid_frames = []
    duplicates = []
    conflicts = []

    for start in range(0, len(images), 64):
        batch = images[start:start + 64]
        for offset, pixels in enumerate(batch):
            index = start + offset
            if np.all(pixels == pixels[0, 0]):
                solid_frames.append(index)

            digest = hashlib.sha256(pixels.tobytes()).digest()
            if digest in seen:
                first = seen[digest]
                duplicates.append((first, index))
                if labels[first] != labels[index]:
                    conflicts.append((first, index))
            else:
                seen[digest] = index

    print("Solid-color frames:", len(solid_frames), "| First 10:", solid_frames[:10])
    print("Exact duplicate copies:", len(duplicates), "| First 10 pairs:", duplicates[:10])
    print("Duplicate copies with conflicting labels:", len(conflicts))

    size = 128
    preview = Image.new("RGB", (85 + 5 * size, len(classes) * size), "black")
    draw = ImageDraw.Draw(preview)

    for row, class_id in enumerate(classes):
        y = row * size
        draw.text((8, y + size // 2), f"Class {class_id}", fill="white")
        candidates = np.flatnonzero(labels == class_id)
        for col, index in enumerate(rng.choice(candidates, 5, replace=False)):
            tile = Image.fromarray(images[int(index)]).resize((size, size))
            preview.paste(tile, (85 + col * size, y))

    preview.save("galaxy_preview.jpg", quality=95)
    print("Saved galaxy_preview.jpg")