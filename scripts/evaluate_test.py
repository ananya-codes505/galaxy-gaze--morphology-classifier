import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from train import CHECKPOINT, ROOT, SPLIT_FILE, GalaxyDataset, NUM_CLASSES


def main():
    device = torch.device("cuda")
    checkpoint = CHECKPOINT.with_name("resnet18_mixed_best.pt")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)

    if state["epoch"] != 4:
        raise ValueError(f"Expected epoch 4, but the checkpoint contains epoch {state['epoch']}.")

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(state["model"])
    model.to(device).eval()

    with np.load(SPLIT_FILE) as splits:
        test_ids = np.sort(splits["test"])
        development_ids = np.concatenate([splits["train"], splits["val"]])

    assert len(test_ids) == len(np.unique(test_ids)) == 2651
    assert np.intersect1d(test_ids, development_ids).size == 0

    dataset = GalaxyDataset(test_ids, ResNet18_Weights.DEFAULT.transforms())
    loader = DataLoader(dataset, batch_size=32, num_workers=0)

    print(f"Evaluating epoch 4 on {len(test_ids):,} test galaxies...", flush=True)
    probabilities = []
    labels = []

    with torch.inference_mode():
        for images, batch_labels in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images.to(device))
            probabilities.append(logits.float().softmax(dim=1).cpu())
            labels.append(batch_labels)

    probs = torch.cat(probabilities).numpy()
    actual = torch.cat(labels).numpy()
    assert len(actual) == len(test_ids)

    predicted = probs.argmax(axis=1)
    wrong = predicted != actual

    # Each row is a true class; each column is a predicted class.
    confusion = np.bincount(
        actual * NUM_CLASSES + predicted,
        minlength=NUM_CLASSES**2,
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    correct = confusion.diagonal()
    denominator = confusion.sum(axis=1) + confusion.sum(axis=0)
    macro_f1 = (2 * correct / np.maximum(denominator, 1)).mean()

    # Same ranking and row-ID tie break used on validation.
    sorted_probs = np.sort(probs, axis=1)
    gap = sorted_probs[:, -1] - sorted_probs[:, -2]
    order = np.lexsort((test_ids, gap))

    budget = len(actual) // 10
    reviewed = order[:budget]
    outside = order[budget:]

    errors = int(wrong.sum())
    caught = int(wrong[reviewed].sum())
    random_expected = budget * errors / len(actual)

    results = {
        "split": "test",
        "epoch": 4,
        "review_rule": "smallest_top_two_probability_gap",
        "test_images": len(actual),
        "accuracy": float((~wrong).mean()),
        "macro_f1": float(macro_f1),
        "total_errors": errors,
        "reviewed": budget,
        "errors_surfaced": caught,
        "share_of_errors_surfaced": caught / errors if errors else None,
        "random_expected_errors": random_expected,
        "lift_over_random": caught / random_expected if errors else None,
        "errors_outside_queue": errors - caught,
        "accuracy_outside_queue": float((~wrong[outside]).mean()),
    }

    output = ROOT / "results" / "test_metrics.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nTest accuracy: {results['accuracy']:.2%}")
    print(f"Test macro-F1: {macro_f1:.4f}")
    print(f"Errors surfaced: {caught} of {errors} total errors in {budget} reviews")
    if errors:
        print(f"Share of all errors surfaced: {caught / errors:.2%}")
        print(f"Random review would surface {random_expected:.1f} errors on average")
        print(f"Lift over random review: {caught / random_expected:.2f}x")
    print(f"Accuracy outside the queue: {results['accuracy_outside_queue']:.2%}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()