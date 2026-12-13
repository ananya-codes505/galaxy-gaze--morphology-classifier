import csv

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18

from train import CHECKPOINT, ROOT, SPLIT_FILE, GalaxyDataset, NUM_CLASSES


def main():
    device = torch.device("cuda")
    path = CHECKPOINT.with_name("resnet18_mixed_best.pt")
    state = torch.load(path, map_location="cpu", weights_only=True)

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    print(f"Evaluating epoch {state['epoch']} on the validation split.", flush=True)

    with np.load(SPLIT_FILE) as splits:
        # GalaxyDataset yields rows in ascending order when shuffle=False.
        row_ids = np.sort(splits["val"])

    dataset = GalaxyDataset(row_ids, ResNet18_Weights.DEFAULT.transforms())
    loader = DataLoader(dataset, batch_size=32, num_workers=0)

    probabilities = []
    true_labels = []
    with torch.inference_mode():
        for images, labels in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images.to(device))
            probabilities.append(logits.float().softmax(dim=1).cpu())
            true_labels.append(labels)

    probs = torch.cat(probabilities).numpy()
    actual = torch.cat(true_labels).numpy()
    assert len(actual) == len(row_ids)

    predicted = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    wrong = predicted != actual

    # Lowest confidence first. Use the dataset row ID to break ties.
    order = np.lexsort((row_ids, confidence))
    budget = len(order) // 10
    review = order[:budget]
    automatic = order[budget:]

    total_errors = int(wrong.sum())
    caught = int(wrong[review].sum())
    random_expected = total_errors * budget / len(order)

    print(f"Validation accuracy: {(~wrong).mean():.2%}")
    print(f"Total mistakes: {total_errors} of {len(order)}")
    print(f"Review budget: {budget} galaxies")
    print(f"Mistakes in review queue: {caught} of {budget}")
    if total_errors:
        print(f"Share of all mistakes caught: {caught / total_errors:.2%}")
        print(f"Random review would catch {random_expected:.1f} mistakes on average")
        print(f"Improvement over random review: {caught / random_expected:.2f}x")
    print(f"Accuracy on remaining {len(automatic)} galaxies: "
          f"{(~wrong[automatic]).mean():.2%}")

    output = ROOT / "results" / "validation_review_queue.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "row_id", "actual", "predicted", "confidence", "in_review_queue",
            *[f"prob_class_{i}" for i in range(NUM_CLASSES)],
        ])
        for rank, i in enumerate(order):
            writer.writerow([
                row_ids[i], actual[i], predicted[i], confidence[i],
                rank < budget, *probs[i],
            ])
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()