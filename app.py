import csv
from pathlib import Path

import h5py
import numpy as np
import streamlit as st
from PIL import Image


ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "results" / "validation_review_queue.csv"
IMAGE_FILE = ROOT / "data" / "Galaxy10_DECals_NoDuplicated.h5"

CLASSES = [
    "Disturbed",
    "Merging",
    "Round smooth",
    "In-between round smooth",
    "Cigar-shaped smooth",
    "Barred spiral",
    "Unbarred tight spiral",
    "Unbarred loose spiral",
    "Edge-on without bulge",
    "Edge-on with bulge",
]

SCENARIOS = {
    "Manufacturing": {
        "unit": "parts",
        "reviewer": "inspector",
        "question": "Which parts should an inspector recheck before shipment?",
        "decision": "An inspection model labels each part as acceptable or defective.",
        "outcome": "Incorrect inspection labels surfaced",
        "measure": (
            "Have inspectors independently assess a sample of released parts as "
            "well as queued parts. Measure escaped defects, unnecessary rework, "
            "and inspector time."
        ),
    },
    "E-commerce": {
        "unit": "listings",
        "reviewer": "catalog editor",
        "question": "Which listings should an editor check before publication?",
        "decision": "A catalog model assigns each product to a category.",
        "outcome": "Incorrect categories surfaced",
        "measure": (
            "Track confirmed category corrections per editor-hour. Audit listings "
            "outside the queue and check whether rare categories receive enough coverage."
        ),
    },
    "Customer support": {
        "unit": "tickets",
        "reviewer": "dispatcher",
        "question": "Which tickets should a dispatcher check before handoff?",
        "decision": "A routing model assigns each incoming ticket to a support team.",
        "outcome": "Incorrect team assignments surfaced",
        "measure": (
            "Track reroutes and time to reach the correct team at equal staffing. "
            "Measure urgent tickets separately because a delayed handoff can have "
            "a larger cost."
        ),
    },
}


@st.cache_data
def load_predictions(path, modified_time):
    # Including the modification time refreshes the cache after a new evaluation.
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    ids = np.array([int(row["row_id"]) for row in rows])
    actual = np.array([int(row["actual"]) for row in rows])
    probs = np.array([
        [float(row[f"prob_class_{i}"]) for i in range(len(CLASSES))]
        for row in rows
    ])
    return ids, actual, probs


@st.cache_data(max_entries=48)
def load_image(row_id):
    # Only read the image the visitor chose.
    with h5py.File(IMAGE_FILE, "r") as file:
        return Image.fromarray(file["images"][row_id])


def review_order(scores, ids):
    # A stable row-ID tie break reproduces the validation experiment.
    return np.lexsort((ids, scores))


def error_counts(queue, wrong, spiral_mixup):
    total = int(wrong[queue].sum())
    spiral = int(spiral_mixup[queue].sum())
    return total, spiral, total - spiral


st.set_page_config(page_title="Galaxy Review Desk", layout="wide")

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1120px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    h1, h2 {
        font-family: Georgia, "Times New Roman", serif !important;
        letter-spacing: -0.035em;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(125, 142, 133, .42);
        border-radius: 8px;
        padding: 12px 14px;
        height: 100%;
    }
    div[data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Galaxy Review Desk")
st.write(
    "A model can classify thousands of galaxies. "
    "An astronomer has time to double-check only a fraction. "
    "Which predictions should reach their desk?"
)

if not PREDICTIONS.exists():
    st.error(
        "The dashboard needs results/validation_review_queue.csv. "
        "Run scripts/review_queue.py from your project folder, then refresh."
    )
    st.stop()

ids, actual, probs = load_predictions(PREDICTIONS, PREDICTIONS.stat().st_mtime_ns)
predicted = probs.argmax(axis=1)
wrong = predicted != actual
confidence = probs.max(axis=1)

sorted_probs = np.sort(probs, axis=1)
gap = sorted_probs[:, -1] - sorted_probs[:, -2]

orders = {
    "Smallest top-two gap": review_order(gap, ids),
    "Lowest confidence": review_order(confidence, ids),
}

n = len(ids)
total_errors = int(wrong.sum())
spiral_mixup = ((actual == 6) & (predicted == 7)) | (
    (actual == 7) & (predicted == 6)
)

st.caption(
    f"Galaxy10 DECaLS · ResNet-18 · {n:,} validation images · "
    f"{(~wrong).mean():.2%} classification accuracy"
)

desk, failures, impact = st.tabs(
    ["Review desk", "Failure analysis", "Beyond astronomy"]
)

with desk:
    st.header("Allocate the review budget")

    left, right = st.columns(2)
    budget_pct = left.slider(
        "Share of galaxies a person can inspect",
        min_value=0,
        max_value=100,
        value=10,
        format="%d%%",
    )
    rule = right.radio("How should the queue be ranked?", list(orders))

    if rule == "Smallest top-two gap":
        st.caption(
            "The closest calls come first. A 48% versus 47% prediction enters "
            "the queue ahead of a 48% versus 12% prediction."
        )
    else:
        st.caption(
            "Galaxies with the lowest winning score come first, regardless "
            "of how close the runner-up class was."
        )

    budget = n * budget_pct // 100
    order = orders[rule]
    reviewed = order[:budget]
    accepted = order[budget:]

    caught = int(wrong[reviewed].sum())
    random_expected = budget * total_errors / n
    remaining_errors = total_errors - caught

    a, b, c = st.columns(3)
    a.metric("Galaxies sent for review", f"{budget:,}")
    b.metric("Errors surfaced", f"{caught} / {total_errors}")
    c.metric(
        "Accuracy outside the queue",
        f"{(~wrong[accepted]).mean():.2%}" if len(accepted) else "—",
    )

    if budget:
        st.write(
            f"At the same budget, random review would surface **{random_expected:.1f} "
            f"errors on average**. This queue surfaces **{caught}**. "
            f"Among the galaxies outside the queue, **{remaining_errors}** "
            "predictions disagree with the dataset label."
        )
    else:
        st.write(f"All {n:,} predictions are accepted. All {total_errors} errors remain.")

    st.divider()
    st.subheader("Inspect an individual decision")

    group = st.radio(
        "Which examples would you like to see?",
        ["Mistakes caught", "Mistakes missed", "Correct predictions flagged"],
        horizontal=True,
    )

    if group == "Mistakes caught":
        candidates = reviewed[wrong[reviewed]]
    elif group == "Mistakes missed":
        missed = accepted[wrong[accepted]]
        candidates = missed[np.argsort(-confidence[missed], kind="stable")]
    else:
        candidates = reviewed[~wrong[reviewed]]

    if not len(candidates):
        st.info("This group is empty at the selected budget.")
    else:
        selected = st.selectbox(
            f"Choose from {len(candidates):,} galaxies",
            options=candidates.tolist(),
            format_func=lambda i: f"Galaxy {ids[i]}",
        )

        image_col, prediction_col = st.columns([1, 2])
        with image_col:
            if IMAGE_FILE.exists():
                st.image(
                    load_image(int(ids[selected])),
                    caption=f"Galaxy10 image · row {ids[selected]}",
                    width=256,
                )
            else:
                st.info("Place the Galaxy10 .h5 file in data/ to view galaxy images.")

        with prediction_col:
            st.markdown(f"**Dataset label:** {CLASSES[actual[selected]]}")
            st.markdown(f"**Model prediction:** {CLASSES[predicted[selected]]}")

            top_two = np.argsort(-probs[selected], kind="stable")[:2]
            for class_id in top_two:
                score = float(probs[selected, class_id])
                st.progress(score, text=f"{CLASSES[class_id]} · {score:.1%}")

            st.caption(
                f"The top two scores differ by "
                f"{100 * gap[selected]:.1f} percentage points."
            )


with failures:
    st.header("Which errors does the queue overlook?")
    st.write(
        "Two visually related classes caused a recurring error: unbarred spirals "
        "with tightly wound arms and unbarred spirals with loosely wound arms. "
        "Compare both review rules at the budget you selected."
    )
    st.caption(f"Current budget: {budget_pct}% · {budget:,} reviews per rule")

    comparisons = []
    for name, ranked in orders.items():
        total, spiral, other = error_counts(ranked[:budget], wrong, spiral_mixup)
        comparisons.append({
            "Review rule": name,
            "Spiral mix-ups caught": spiral,
            "Other errors caught": other,
            "Total errors caught": total,
        })
    st.dataframe(comparisons, hide_index=True, use_container_width=True)

    gap_result, confidence_result = comparisons
    spiral_delta = (
        gap_result["Spiral mix-ups caught"] - confidence_result["Spiral mix-ups caught"]
    )
    other_delta = gap_result["Other errors caught"] - confidence_result["Other errors caught"]

    st.write(
        f"Across all validation images, the model confused these two classes "
        f"**{int(spiral_mixup.sum())} times**. Switching from lowest confidence "
        f"to smallest gap changes spiral errors caught by **{spiral_delta:+d}** "
        f"and other errors caught by **{other_delta:+d}**."
    )

    st.subheader("Most frequent mistakes outside the queue")
    st.caption(f"Using {rule.lower()} at the current budget.")

    missed_rows = accepted[wrong[accepted]]
    if len(missed_rows):
        pairs, counts = np.unique(
            np.column_stack((actual[missed_rows], predicted[missed_rows])),
            axis=0,
            return_counts=True,
        )
        top = np.argsort(-counts, kind="stable")[:5]
        st.dataframe(
            [
                {
                    "Dataset label": CLASSES[pairs[i, 0]],
                    "Predicted class": CLASSES[pairs[i, 1]],
                    "Missed cases": int(counts[i]),
                }
                for i in top
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("Every validation mistake is inside the review queue.")

    with st.expander("How the training pipeline changed"):
        st.write(
            "The first epoch took 87 minutes on an RTX 3050. Reading images in "
            "storage order cut training time, but 23 of 32 blocks contained "
            "training examples from only one class. Validation accuracy fell to 15.62%."
        )
        st.write(
            "A retry from the epoch 1 weights shuffled image IDs globally, then "
            "gathered pixels into a bounded memory buffer. Training, validation, "
            "and saving took 2 minutes 55 seconds. The retry reached 77.40% "
            "validation accuracy. Epoch 4 later earned the best validation macro-F1 "
            "of 0.7827."
        )


with impact:
    st.header("Where else could a review queue help?")
    st.write(
        "The transferable idea is prioritizing a person's limited attention. "
        "Choose a workflow and estimate what a review team could handle in a day."
    )

    domain = st.radio("Workflow", list(SCENARIOS), horizontal=True)
    scenario = SCENARIOS[domain]
    st.subheader(scenario["question"])
    st.write(scenario["decision"])
    st.caption(
        "Scenario calculator. These inputs are hypothetical. Galaxy validation "
        "results are used only in the first two tabs."
    )

    controls, results = st.columns(2)
    with controls:
        daily_volume = st.number_input(
            f"Incoming {scenario['unit']} per day",
            min_value=1,
            max_value=1_000_000,
            value=1000,
            step=1,
        )
        review_pct = st.slider("Daily review budget", 0, 100, 10, format="%d%%")
        queue_error_pct = st.slider(
            "Assumed error rate among queued cases", 0, 100, 30, format="%d%%"
        )
        minutes = st.slider(f"Minutes per {scenario['reviewer']} check", 1, 30, 3)

    daily_reviews = int(daily_volume) * review_pct // 100
    expected_errors = daily_reviews * queue_error_pct / 100
    hours = daily_reviews * minutes / 60

    with results:
        st.metric("Daily cases to inspect", f"{daily_reviews:,}")
        st.metric(f"{scenario['outcome']} per day", f"{expected_errors:,.1f}")
        st.metric("Daily reviewer workload", f"{hours:,.1f} hours")

    st.write(
        f"At these settings, a {scenario['reviewer']} team would need **{hours:.1f} "
        f"hours per day** to inspect **{daily_reviews:,} {scenario['unit']}**. "
        "The estimated error count assumes the selected queue error rate. "
        "Actual corrections also depend on reviewer decisions."
    )
    st.markdown("**How to measure real impact in a pilot**")
    st.write(scenario["measure"])