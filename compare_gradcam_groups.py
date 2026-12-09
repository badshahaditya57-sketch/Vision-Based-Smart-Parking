from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch

from train_cnn import ParkingCNN
from gradcam import generate_gradcam

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed_data"
MODEL_PATH = ROOT / "outputs" / "cnn_final" / "final_model.pth"
PREDICTIONS_PATH = ROOT / "outputs" / "fair_model_comparison" / "oof_predictions.csv"
ERROR_REPORT = ROOT / "outputs" / "gradcam_hard_cases" / "spatial_analysis.csv"
OUTPUT_DIR = ROOT / "outputs" / "gradcam_hard_cases"

DATES = ["2012-11-06", "2012-11-07", "2012-10-30", "2012-10-23"]

def analyze_map(cam):
    cam = np.maximum(cam.astype(np.float64), 0)
    total = cam.sum()

    if total <= 1e-12:
        return {}

    h, w = cam.shape
    normalized = cam / total

    flat = np.sort(cam.ravel())
    top_count = max(1, int(np.ceil(0.20 * flat.size)))
    top_share = flat[-top_count:].sum() / total

    y1, y2 = int(h * 0.20), int(h * 0.80)
    x1, x2 = int(w * 0.20), int(w * 0.80)
    centre_share = normalized[y1:y2, x1:x2].sum()

    probabilities = normalized.ravel()
    probabilities = probabilities[probabilities > 0]
    entropy = -(probabilities * np.log(probabilities)).sum()
    entropy /= np.log(cam.size)

    return {
        "top20_share": float(top_share),
        "centre_share": float(centre_share),
        "entropy": float(entropy),
    }

def is_true(value):
    return str(value).strip().lower() in {"true", "1", "1.0"}

print("Loading model and prediction records...")

checkpoint = torch.load(MODEL_PATH, map_location="cpu")
model = ParkingCNN()
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

predictions = pd.read_csv(PREDICTIONS_PATH)
errors = pd.read_csv(ERROR_REPORT)

predictions = predictions[
    (predictions["model"] == "Lightweight CNN") &
    (predictions["date"].astype(str).isin(DATES))
].copy()

predictions["is_correct"] = predictions["correct"].apply(is_true)

counts = errors.groupby("date").size().to_dict()
selected = []

for date in DATES:
    count = int(counts.get(date, 0))

    correct_rows = predictions[
        (predictions["date"].astype(str) == date) &
        (predictions["is_correct"])
    ]

    if len(correct_rows) < count:
        raise RuntimeError(
            f"Not enough correct samples for {date}: "
            f"needed {count}, found {len(correct_rows)}"
        )

    chosen = correct_rows.sample(n=count, random_state=42)
    selected.append(chosen)

correct_samples = pd.concat(selected, ignore_index=True)

results = []

def process(rows, group_name):
    for index, row in rows.iterrows():
        crop_path = DATA_DIR / str(row["crop_path"])
        image = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            print(f"Missing image: {crop_path}")
            continue

        image = cv2.resize(image, (64, 128), interpolation=cv2.INTER_AREA)
        image = image.astype(np.float32) / 255.0
        tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)

        target_class = int(row["predicted_label"])
        cam, _ = generate_gradcam(model, tensor, target_class)
        metrics = analyze_map(cam)

        results.append({
            "group": group_name,
            "date": str(row["date"]),
            "crop_path": str(row["crop_path"]),
            "true_label": int(row["true_label"]),
            "predicted_label": int(row["predicted_label"]),
            **metrics,
        })

        print(f"{group_name}: {row['date']} | {row['crop_path']}")

print("\nAnalyzing correctly classified samples...")
process(correct_samples, "correct")

print("\nAnalyzing misclassified samples...")
incorrect_samples = []

for date in DATES:
    count = int(counts.get(date, 0))

    date_errors = predictions[
        (predictions["date"].astype(str) == date) &
        (~predictions["is_correct"])
    ]

    if len(date_errors) < count:
        raise RuntimeError(f"Not enough incorrect samples for {date}")

    incorrect_samples.append(
        date_errors.sample(n=count, random_state=42)
    )

incorrect_samples = pd.concat(incorrect_samples, ignore_index=True)

print(f"Selected incorrect samples: {len(incorrect_samples)}")

process(incorrect_samples, "incorrect")

result_df = pd.DataFrame(results)
result_df.to_csv(
    OUTPUT_DIR / "correct_vs_incorrect_spatial_analysis.csv",
    index=False
)

print("\n===== GROUP COMPARISON =====")

summary = result_df.groupby("group").agg(
    samples=("crop_path", "count"),
    avg_top20=("top20_share", "mean"),
    avg_centre=("centre_share", "mean"),
    avg_entropy=("entropy", "mean"),
).round(4)

print(summary.to_string())

print("\nSaved:")
print(OUTPUT_DIR / "correct_vs_incorrect_spatial_analysis.csv")

