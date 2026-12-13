import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

from train import CHECKPOINT, SPLIT_FILE, GalaxyDataset, NUM_CLASSES
from train_mixed import MixedTrainingData


FINAL_EPOCH = 5
EPOCH2 = CHECKPOINT.with_name("resnet18_epoch2_mixed.pt")
LATEST = CHECKPOINT.with_name("resnet18_mixed_latest.pt")
BEST = CHECKPOINT.with_name("resnet18_mixed_best.pt")


def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def validate(model, loader, device):
    model.eval()
    confusion = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)

    with torch.inference_mode():
        for images, labels in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                predictions = model(images.to(device)).argmax(dim=1).cpu()

            pairs = labels * NUM_CLASSES + predictions
            confusion += pairs.bincount(minlength=NUM_CLASSES ** 2).reshape(
                NUM_CLASSES, NUM_CLASSES
            )

    correct = confusion.diag()
    actual = confusion.sum(dim=1)
    predicted = confusion.sum(dim=0)
    assert actual.sum().item() == len(loader.dataset)

    accuracy = correct.sum().item() / len(loader.dataset)
    macro_f1 = (2 * correct / (actual + predicted).clamp_min(1)).mean().item()
    return accuracy, macro_f1, correct[4].item(), actual[4].item()


def main():
    # First run starts from epoch 2. Later runs resume the last completed epoch.
    source = LATEST if LATEST.exists() else EPOCH2
    state = torch.load(source, map_location="cpu", weights_only=True)
    first_epoch = state["epoch"] + 1

    if first_epoch > FINAL_EPOCH:
        print(f"Already trained through epoch {state['epoch']}.")
        return

    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(device), flush=True)
    print(f"Loaded {source.name}. Starting epoch {first_epoch}.", flush=True)

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(state["model"])
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
    optimizer.load_state_dict(state["optimizer"])

    scaler = torch.amp.GradScaler("cuda")
    scaler.load_state_dict(state["scaler"])
    criterion = nn.CrossEntropyLoss()

    # Epoch 2 remains eligible to win if none of the later epochs improve.
    best_f1 = state.get("best_f1", state["val_macro_f1"])
    best_epoch = state.get("best_epoch", state["epoch"])
    if source == EPOCH2:
        save_checkpoint(state, BEST)
    del state

    preprocess = ResNet18_Weights.DEFAULT.transforms()
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        preprocess,
    ])

    with np.load(SPLIT_FILE) as splits:
        train_indices = splits["train"]
        val_indices = splits["val"]

    val_data = GalaxyDataset(val_indices, preprocess)
    val_loader = DataLoader(val_data, batch_size=32, num_workers=0)

    for epoch in range(first_epoch, FINAL_EPOCH + 1):
        # A new seed gives each epoch a different global shuffle.
        seed = 42 + epoch
        torch.manual_seed(seed)
        train_data = MixedTrainingData(train_indices, train_transform, seed=seed)
        train_loader = DataLoader(train_data, batch_size=32, num_workers=0)

        model.train()
        start = time.perf_counter()
        total_loss = 0.0
        seen = 0

        for step, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(images), labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            seen += labels.size(0)
            total_loss += loss.item() * labels.size(0)

            if step == 1 or step % 50 == 0:
                print(f"Epoch {epoch} | batch {step}/{len(train_loader)}", flush=True)

        assert seen == len(train_data)
        accuracy, macro_f1, class4_correct, class4_total = validate(
            model, val_loader, device
        )

        improved = macro_f1 > best_f1
        if improved:
            best_f1 = macro_f1
            best_epoch = epoch

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "val_macro_f1": macro_f1,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
        }
        if improved:
            save_checkpoint(state, BEST)
        save_checkpoint(state, LATEST)

        print(f"\nEpoch {epoch} | train loss {total_loss / seen:.4f}")
        print(f"Validation accuracy: {accuracy:.2%}")
        print(f"Validation macro-F1: {macro_f1:.4f}")
        print(f"Class 4 recall: {class4_correct}/{class4_total}")
        print(f"Time including validation and save: {time.perf_counter() - start:.0f}s")
        print(f"Best so far: epoch {best_epoch}, macro-F1 {best_f1:.4f}\n", flush=True)


if __name__ == "__main__":
    main()