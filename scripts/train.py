import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, IterableDataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18


ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "Galaxy10_DECals_NoDuplicated.h5"
SPLIT_FILE = ROOT / "data" / "galaxy10_splits.npz"
CHECKPOINT = ROOT / "checkpoints" / "resnet18_latest.pt"
NUM_CLASSES = 10


class GalaxyDataset(IterableDataset):
    def __init__(self, indices, transform, shuffle=False):
        self.indices = np.sort(indices)
        self.transform = transform
        self.shuffle = shuffle

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        with h5py.File(DATA_FILE, "r") as file:
            images = file["images"]
            labels = file["ans"][:].reshape(-1)

            # The HDF5 file stores patches from 553 galaxies together.
            # Reading aligned blocks lets us reuse the decompressed pixels.
            block_size = images.chunks[0]
            starts = np.arange(0, len(images), block_size)

            if self.shuffle:
                starts = starts[torch.randperm(len(starts)).numpy()]

            for start in starts:
                stop = min(start + block_size, len(images))

                # Select only rows assigned to this split.
                left, right = np.searchsorted(self.indices, [start, stop])
                rows = self.indices[left:right]
                if len(rows) == 0:
                    continue

                block = images[start:stop]

                if self.shuffle:
                    rows = rows[torch.randperm(len(rows)).numpy()]

                for row in rows:
                    image = Image.fromarray(block[row - start])
                    yield self.transform(image), int(labels[row])

                del block


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1,
                        help="Total epoch number to train through")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check your Python environment.")

    if args.resume and not CHECKPOINT.exists():
        raise FileNotFoundError(f"Cannot resume. Checkpoint missing: {CHECKPOINT}")

    if CHECKPOINT.exists() and not args.resume:
        raise FileExistsError("A checkpoint already exists. Run with --resume.")

    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(device), flush=True)

    torch.manual_seed(42)
    weights = ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        preprocess,
    ])

    with np.load(SPLIT_FILE) as splits:
        train_data = GalaxyDataset(splits["train"], train_transform, shuffle=True)
        val_data = GalaxyDataset(splits["val"], preprocess)

    # One reader streams each block once per pass.
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": 0,
        "pin_memory": True,
    }
    train_loader = DataLoader(train_data, **loader_options)
    val_loader = DataLoader(val_data, **loader_options)

    model = resnet18(weights=None if args.resume else weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    first_epoch = 1
    best_f1 = -1.0

    if args.resume:
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        first_epoch = state["epoch"] + 1
        best_f1 = state["best_f1"]
        del state
        print(f"Loaded checkpoint from epoch {first_epoch - 1}.", flush=True)

    if first_epoch > args.epochs:
        print(f"Training already completed through epoch {first_epoch - 1}.")
        return

    CHECKPOINT.parent.mkdir(exist_ok=True)

    for epoch in range(first_epoch, args.epochs + 1):
        torch.manual_seed(42 + epoch)
        model.train()
        loss_sum = 0.0
        train_start = time.perf_counter()

        for step, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item() * labels.size(0)

            if step == 1 or step % 50 == 0:
                elapsed = time.perf_counter() - train_start
                print(
                    f"Epoch {epoch} | training batch {step}/{len(train_loader)} "
                    f"| elapsed {elapsed:.0f}s",
                    flush=True,
                )

        train_seconds = time.perf_counter() - train_start

        print("Running validation...", flush=True)
        val_start = time.perf_counter()
        model.eval()
        confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)

        with torch.inference_mode():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)

                with torch.autocast("cuda", dtype=torch.float16):
                    predictions = model(images).argmax(dim=1).cpu()

                pairs = labels * NUM_CLASSES + predictions
                counts = torch.bincount(pairs, minlength=NUM_CLASSES ** 2)
                confusion += counts.reshape(NUM_CLASSES, NUM_CLASSES)

        correct = confusion.diag()
        actual = confusion.sum(dim=1)
        predicted_counts = confusion.sum(dim=0)

        accuracy = (correct.sum() / confusion.sum()).item()
        per_class_f1 = 2 * correct / (actual + predicted_counts).clamp_min(1)
        macro_f1 = per_class_f1.mean().item()
        class4_recall = (correct[4] / actual[4]).item()
        val_seconds = time.perf_counter() - val_start

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(model.state_dict(), CHECKPOINT.with_name("resnet18_best.pt"))

        # Replace the latest checkpoint only after the new one finishes writing.
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "best_f1": best_f1,
        }
        temporary = CHECKPOINT.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(CHECKPOINT)

        print(f"\nEpoch {epoch} | train loss {loss_sum / len(train_data):.4f}")
        print(f"Validation accuracy: {accuracy:.2%}")
        print(f"Validation macro-F1: {macro_f1:.4f}")
        print(f"Class 4 recall: {class4_recall:.2%} ({correct[4]}/{actual[4]})")
        print(f"Time: training {train_seconds:.0f}s | validation {val_seconds:.0f}s")
        print(f"Checkpoint: {CHECKPOINT}", flush=True)


if __name__ == "__main__":
    main()