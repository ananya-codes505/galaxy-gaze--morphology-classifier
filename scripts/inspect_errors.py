import csv
from collections import Counter
from pathlib import Path

import h5py
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA_FILE = ROOT / "data" / "Galaxy10_DECals_NoDuplicated.h5"

with (RESULTS / "validation_review_queue.csv").open(newline="") as file:
    rows = list(csv.DictReader(file))

errors = [row for row in rows if row["actual"] != row["predicted"]]
missed = [row for row in errors if row["in_review_queue"] == "False"]
caught = [row for row in errors if row["in_review_queue"] == "True"]

missed.sort(key=lambda row: float(row["confidence"]), reverse=True)
caught.sort(key=lambda row: float(row["confidence"]))

print(f"Mistakes outside the queue: {len(missed)}")
print(f"Mistakes inside the queue: {len(caught)}")
print("\nMost frequent class confusions outside the queue:")
pairs = Counter((row["actual"], row["predicted"]) for row in missed)
for (actual, predicted), count in pairs.most_common(5):
    print(f"  Actual {actual} -> predicted {predicted}: {count} galaxies")

groups = [
    ("Most confident mistakes that escaped review", missed[:5]),
    ("Least confident mistakes caught by review", caught[:5]),
]

sheet = Image.new("RGB", (1000, 550), "white")
draw = ImageDraw.Draw(sheet)

with h5py.File(DATA_FILE, "r") as data:
    for group_index, (title, examples) in enumerate(groups):
        top = group_index * 275
        draw.text((10, top + 6), title, fill="black")

        for col, row in enumerate(examples):
            x = col * 200 + 10
            row_id = int(row["row_id"])
            image = Image.fromarray(data["images"][row_id])
            image.thumbnail((180, 180))
            sheet.paste(image, (x, top + 28))

            confidence = float(row["confidence"])
            draw.text((x, top + 214), f"Galaxy row {row_id}", fill="black")
            draw.text((x, top + 230),
                      f"Actual {row['actual']} | Predicted {row['predicted']}",
                      fill="black")
            draw.text((x, top + 246),
                      f"Model confidence: {confidence:.1%}", fill="black")

output = RESULTS / "validation_errors.jpg"
sheet.save(output, quality=95)
print(f"\nSaved: {output}")

print("\nReview performance for tight vs. loose spiral mix-ups:")
for actual, predicted in [("6", "7"), ("7", "6")]:
    pair_errors = [
        row for row in errors
        if row["actual"] == actual and row["predicted"] == predicted
    ]
    flagged = sum(row["in_review_queue"] == "True" for row in pair_errors)
    total = len(pair_errors)
    if total:
        print(f"  {actual} -> {predicted}: caught {flagged}/{total} "
              f"({flagged / total:.1%}), missed {total - flagged}")


def top_two_gap(row):
    scores = sorted(
        (float(row[f"prob_class_{i}"]) for i in range(10)),
        reverse=True,
    )
    return scores[0] - scores[1]


budget = sum(row["in_review_queue"] == "True" for row in rows)
current_queue = [row for row in rows if row["in_review_queue"] == "True"]
gap_queue = sorted(rows, key=lambda row: (top_two_gap(row), int(row["row_id"])))[:budget]

print(f"\nComparing review rules at the same budget of {budget} galaxies:")
for name, queue in [("Lowest confidence", current_queue), ("Smallest gap", gap_queue)]:
    caught_errors = [row for row in queue if row["actual"] != row["predicted"]]
    spiral_mixups = sum(
        {row["actual"], row["predicted"]} == {"6", "7"}
        for row in caught_errors
    )
    print(f"{name}: {len(caught_errors)} total errors caught, "
          f"including {spiral_mixups} tight/loose mix-ups")        