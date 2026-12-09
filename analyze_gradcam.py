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
REPORT_PATH = ROOT / "outputs" / "gradcam_hard_cases" / "gradcam_report.csv"
OUTPUT_PATH = ROOT / "outputs" / "gradcam_hard_cases" / "spatial_analysis.csv"

device = torch.device("cpu")

print("Loading trained CNN...")
checkpoint = torch.load(MODEL_PATH, map_location=device)
model = ParkingCNN()
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

report = pd.read_csv(REPORT_PATH)
results = []

def analyze_map(cam):
    cam = np.maximum(cam.astype(np.float64), 0)
    total = cam.sum()

    if total <= 1e-12:
        return {
            "top_20_percent_activation_share": np.nan,
            "centre_activation_share": np.nan,
            "edge_activation_share": np.nan,
            "centroid_x": np.nan,
            "centroid_y": np.nan,
            "normalized_entropy": np.nan,
        }

    h, w = cam.shape
    normalized = cam / total

    # Share of activation contained in the strongest 20% of pixels.
    flat = np.sort(cam.ravel())
    top_count = max(1, int(np.ceil(0.20 * flat.size)))
    top_share = flat[-top_count:].sum() / total

    # Central 60% of the image.
    y1, y2 = int(h * 0.20), int(h * 0.80)
    x1, x2 = int(w * 0.20), int(w * 0.80)
    centre_share = normalized[y1:y2, x1:x2].sum()

    # Activation-weighted centre of attention.
    yy, xx = np.mgrid[0:h, 0:w]
    centroid_x = (normalized * xx).sum() / max(w - 1, 1)
    centroid_y = (normalized * yy).sum() / max(h - 1, 1)

    # Normalized spatial entropy: 0 = concentrated, 1 = uniform.
    probabilities = normalized.ravel()
    probabilities = probabilities[probabilities > 0]
    entropy = -(probabilities * np.log(probabilities)).sum()
    max_entropy = np.log(cam.size)
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

    return {
        "top_20_percent_activation_share": float(top_share),
        "centre_activation_share": float(centre_share),
        "edge_activation_share": float(1 - centre_share),
        "centroid_x": float(centroid_x),
        "centroid_y": float(centroid_y),
        "normalized_entropy": float(normalized_entropy),
    }

print(f"Analyzing {len(report)} samples...")

for index, row in report.iterrows():
    crop_path = DATA_DIR / str(row["crop_path"])

    image = cv2.imread(str(crop_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Skipped missing image: {crop_path}")
        continue

    image = cv2.resize(image, (64, 128), interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0

    tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device)

    predicted_class = int(row["predicted_label"])
    cam, logits = generate_gradcam(model, tensor, predicted_class)

    metrics = analyze_map(cam)

    results.append({
        "date": row["date"],
        "crop_path": row["crop_path"],
        "true_class": row["true_class"],
        "predicted_class": row["predicted_class"],
        "confidence": row["confidence"],
        **metrics,
    })

    print(
        f"{index + 1}/{len(report)} | {row['date']} | "
        f"Top activation share: "
        f"{metrics['top_20_percent_activation_share']:.3f}"
    )

output = pd.DataFrame(results)
output.to_csv(OUTPUT_PATH, index=False)

print("\n===== GRAD-CAM SPATIAL ANALYSIS COMPLETE =====")
print(f"Samples analyzed: {len(output)}")
print(f"Average top-20% activation share: "
      f"{output['top_20_percent_activation_share'].mean():.3f}")
print(f"Average centre activation share: "
      f"{output['centre_activation_share'].mean():.3f}")
print(f"Average normalized entropy: "
      f"{output['normalized_entropy'].mean():.3f}")
print(f"\nSaved report: {OUTPUT_PATH}")
