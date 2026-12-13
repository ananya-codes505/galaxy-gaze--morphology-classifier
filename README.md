# Galaxy Gaze — Morphology Classifier

A deep learning classifier for 10 galaxy shapes, with an interactive dashboard that asks a practical question: **if a person can review only 10% of predictions, which galaxies should they inspect?**

The project fine-tunes ResNet-18 on Galaxy10 DECaLS. It ranks predictions for review using the gap between the model’s two highest class scores.

## Results

The checkpoint and review rule were chosen using the validation split. These results are from **2,651 held-out test images**.

| Measure | Test result |
| --- | ---: |
| Classification accuracy | 82.23% |
| Macro-F1 | 0.8062 |
| Total classification errors | 471 |
| Images sent for review | 265 (10%) |
| Errors surfaced in the review queue | 158 of 471 (33.55%) |
| Errors expected from random review | 47.1 |
| Review yield compared with random | 3.36× |
| Accuracy on images outside the queue | 86.88% |

An error means the predicted class differs from the dataset label. “Surfaced” means the image entered the queue. A person would still need to inspect and correct it. The 2,386 images outside the queue contained 313 errors.

The [test metrics](results/test_metrics.json) are saved in the repository. The dashboard explores **validation predictions**, while the table above reports the final held-out test evaluation.

## Interactive dashboard

The Streamlit dashboard lets visitors:

- Change how many galaxies can be reviewed and see how many errors the queue surfaces.
- Compare ranking by the smallest gap between the top two scores with ranking by the lowest winning score.
- Inspect actual galaxies, model predictions, and class confusions.
- Explore hypothetical review workloads in manufacturing, e-commerce, and customer support.

The examples from other fields are **scenarios**, not measured results from those fields.

## Run the dashboard

Use Python 3.11. Install PyTorch and torchvision for your machine using the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then run these commands from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pillow h5py streamlit
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The committed prediction CSV powers the dashboard metrics. To display galaxy images, download [Galaxy10_DECals_NoDuplicated.h5](https://zenodo.org/records/10845026) and put it at `data/Galaxy10_DECals_NoDuplicated.h5`. The file is about 2.7 GB and is excluded from Git. Its published MD5 checksum is `a920094d5e470e3705f4691c0d6dff54`.

## Reproduce the experiment

With the dataset in `data/` and a working CUDA installation, run these commands from the project folder:

```powershell
.\.venv\Scripts\python.exe scripts/audit_data.py
.\.venv\Scripts\python.exe scripts/make_splits.py
.\.venv\Scripts\python.exe scripts/train.py --epochs 1
.\.venv\Scripts\python.exe scripts/train_mixed.py
.\.venv\Scripts\python.exe scripts/continue_training.py
.\.venv\Scripts\python.exe scripts/review_queue.py
.\.venv\Scripts\python.exe scripts/evaluate_test.py
```

The fixed split contains **12,372 training**, **2,651 validation**, and **2,651 test** images. One solid-color image was excluded. The best checkpoint is selected by validation macro-F1 and saved as `checkpoints/resnet18_mixed_best.pt`.

Model weights are excluded from Git, so reproducing the test evaluation requires training locally.

## What I learned from the data pipeline

The source HDF5 file stores compressed image patches across many galaxies. Reading galaxies one at a time made the first epoch take about **87 minutes** on an RTX 3050 laptop.

Reading images in blocks made training faster, but **23 of 32 blocks** contained training examples from just one class. Feeding those blocks to the model in order dropped validation accuracy to **15.62%**. I then shuffled the training indices globally and gathered the images into a bounded RAM buffer. The corrected epoch 2 run took **2 minutes 55 seconds**, including validation, and reached **77.40% validation accuracy**.

Epoch 4 achieved the best validation macro-F1, **0.7827**, and was used for the held-out test.

## Data and files

Galaxy10 DECaLS uses images from the DESI Legacy Imaging Surveys and morphology labels derived from Galaxy Zoo volunteers. See the [dataset record](https://zenodo.org/records/10845026) and [Galaxy10 project](https://github.com/henrysky/Galaxy10) for provenance and citation.

- `app.py` — interactive Streamlit dashboard
- `scripts/` — data audit, training, review analysis, and test evaluation
- `data/galaxy10_splits.npz` — fixed train, validation, and test row indices
- `results/validation_review_queue.csv` — predictions used by the dashboard
- `results/test_metrics.json` — held-out test summary
