import time

import h5py
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, IterableDataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from train import CHECKPOINT, DATA_FILE, SPLIT_FILE, GalaxyDataset, NUM_CLASSES


class MixedTrainingData(IterableDataset):
    def __init__(self, indices, transform, seed):
        self.indices = indices
        self.transform = transform
        self.seed = seed

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)

        # Shuffle the entire training split first. Every row appears once.
        shuffled = rng.permutation(self.indices)

        with h5py.File(DATA_FILE, "r") as file:
            images = file["images"]
            labels = file["ans"][:].reshape(-1)
            block_size = images.chunks[0]

            for group in np.array_split(shuffled, 4):
                # Gather in disk order for speed, then train in shuffled order.
                order = np.argsort(group)
                sorted_rows = group[order]
                buffer = np.empty((len(group), *images.shape[1:]), dtype=images.dtype)

                for start in range(0, len(images), block_size):
                    stop = min(start + block_size, len(images))
                    left, right = np.searchsorted(sorted_rows, [start, stop])
                    if left == right:
                        continue

                    block = images[start:stop]
                    rows = sorted_rows[left:right]
                    buffer[order[left:right]] = block[rows - start]
                    del block

                for pixels, row in zip(buffer, group):
                    yield self.transform(Image.fromarray(pixels)), int(labels[row])

                del pixels, buffer


def main():
    torch.manual_seed(44)
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(device), flush=True)

    # Use separate filenames so both earlier checkpoints stay available.
    source = CHECKPOINT.with_name("resnet18_best.pt")
    output = CHECKPOINT.with_name("resnet18_epoch2_mixed.pt")

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    model.to(device)
    print(f"Loaded {source.name}", flush=True)

    preprocess = ResNet18_Weights.DEFAULT.transforms()
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        preprocess,
    ])

    with np.load(SPLIT_FILE) as splits:
        train_data = MixedTrainingData(splits["train"], train_transform, seed=44)
        val_data = GalaxyDataset(splits["val"], preprocess)

    # A single reader keeps one shuffle buffer in memory.
    train_loader = DataLoader(train_data, batch_size=32, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=32, num_workers=0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    scaler = torch.amp.GradScaler("cuda")
    criterion = nn.CrossEntropyLoss()

    start = time.perf_counter()
    model.train()
    total_loss = 0.0
    seen = 0

    for step, (images, labels) in enumerate(train_loader, start=1):
        if step == 1:
            print("First batch class counts (IDs 0–9):", labels.bincount(
                minlength=NUM_CLASSES
            ).tolist(), flush=True)

        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.float16):
            loss = criterion(model(images), labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        seen += labels.size(0)
        total_loss += loss.item() * labels.size(0)

        if step == 1 or step % 50 == 0:
            print(f"Batch {step}/{len(train_loader)} | "
                  f"{time.perf_counter() - start:.0f}s elapsed", flush=True)

    assert seen == len(train_data)
    train_seconds = time.perf_counter() - start
    print("Running validation...", flush=True)
    val_start = time.perf_counter()

    model.eval()
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    with torch.inference_mode():
        for images, labels in val_loader:
            with torch.autocast("cuda", dtype=torch.float16):
                predictions = model(images.to(device)).argmax(dim=1).cpu()
            pairs = labels * NUM_CLASSES + predictions
            confusion += pairs.bincount(minlength=NUM_CLASSES ** 2).reshape(
                NUM_CLASSES, NUM_CLASSES
            )

    correct = confusion.diag()
    actual = confusion.sum(dim=1)
    assert actual.sum().item() == len(val_data)
    accuracy = correct.sum().item() / len(val_data)
    macro_f1 = (2 * correct / (actual + confusion.sum(dim=0)).clamp_min(1)).mean().item()

    torch.save({
        "epoch": 2,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "val_macro_f1": macro_f1,
    }, output)

    print(f"Train loss: {total_loss / seen:.4f}")
    print(f"Validation accuracy: {accuracy:.2%}")
    print(f"Validation macro-F1: {macro_f1:.4f}")
    print(f"Class 4 recall: {correct[4].item()}/{actual[4].item()}")
    print(f"Time: training {train_seconds:.0f}s | "
          f"validation and save {time.perf_counter() - val_start:.0f}s")
    print(f"Saved: {output.name}")


if __name__ == "__main__":
    main()