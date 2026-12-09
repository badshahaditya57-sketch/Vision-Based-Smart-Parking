from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from train_cnn import ParkingCNN

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed_data"
PREDICTIONS = ROOT / "outputs" / "fair_model_comparison" / "oof_predictions.csv"
MODEL_PATH = ROOT / "outputs" / "cnn_final" / "final_model.pth"
OUTPUT_DIR = ROOT / "outputs" / "robustness_experiment"

IMAGE_WIDTH = 64
IMAGE_HEIGHT = 128
BATCH_SIZE = 64
SEED = 42

torch.set_num_threads(2)
device = torch.device("cpu")


def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model = ParkingCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def transform(image, condition, rng):
    image = image.astype(np.float32)

    if condition == "brightness_0.7":
        image = image * 0.7
    elif condition == "brightness_1.3":
        image = image * 1.3
    elif condition == "contrast_0.7":
        image = (image - 127.5) * 0.7 + 127.5
    elif condition == "contrast_1.3":
        image = (image - 127.5) * 1.3 + 127.5
    elif condition == "gaussian_blur_3x3":
        image = cv2.GaussianBlur(image, (3, 3), 0)
    elif condition == "gaussian_noise_sigma10":
        noise = rng.normal(0, 10, image.shape)
        image = image + noise

    return np.clip(image, 0, 255).astype(np.uint8)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not PREDICTIONS.exists() or not MODEL_PATH.exists():
        raise FileNotFoundError("Required predictions or CNN checkpoint not found.")

    df = pd.read_csv(PREDICTIONS)
    df = df[df["model"] == "Lightweight CNN"].drop_duplicates("crop_path")

    if df.empty:
        raise ValueError("No Lightweight CNN samples found.")

    print(f"Loading {len(df)} samples...")
    images = []
    labels = []
    valid_paths = []

    for row in df.itertuples(index=False):
        image_path = DATA_DIR / row.crop_path
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        image = cv2.resize(
            image,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

        images.append(image)
        labels.append(int(row.true_label))
        valid_paths.append(row.crop_path)

    if not images:
        raise ValueError("No dataset images could be loaded.")

    y_true = np.asarray(labels, dtype=np.int64)
    print(f"Successfully loaded: {len(images)} images")

    model = load_model()
    conditions = [
        "original",
        "brightness_0.7",
        "brightness_1.3",
        "contrast_0.7",
        "contrast_1.3",
        "gaussian_blur_3x3",
        "gaussian_noise_sigma10",
    ]

    rng = np.random.default_rng(SEED)
    summary = []
    prediction_rows = []

    for condition in conditions:
        print(f"\nEvaluating: {condition}")
        all_predictions = []

        for start in range(0, len(images), BATCH_SIZE):
            batch_images = images[start:start + BATCH_SIZE]

            transformed = [
                image if condition == "original"
                else transform(image, condition, rng)
                for image in batch_images
            ]

            batch = np.stack(transformed).astype(np.float32) / 255.0
            batch = torch.from_numpy(batch[:, np.newaxis, :, :])

            with torch.inference_mode():
                logits = model(batch.to(device))
                predictions = logits.argmax(dim=1).cpu().numpy()

            all_predictions.extend(predictions.tolist())

        all_predictions = np.asarray(all_predictions, dtype=np.int64)

        accuracy = accuracy_score(y_true, all_predictions)
        macro_f1 = f1_score(
            y_true,
            all_predictions,
            average="macro",
            zero_division=0,
        )

        summary.append({
            "condition": condition,
            "samples": len(y_true),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
        })

        for path, true_label, predicted_label in zip(
            valid_paths, y_true, all_predictions
        ):
            prediction_rows.append({
                "condition": condition,
                "crop_path": path,
                "true_label": int(true_label),
                "predicted_label": int(predicted_label),
                "correct": bool(true_label == predicted_label),
            })

        print(f"Accuracy: {accuracy:.4f} | Macro-F1: {macro_f1:.4f}")

    summary_df = pd.DataFrame(summary)
    baseline_accuracy = summary_df.loc[
        summary_df["condition"] == "original", "accuracy"
    ].iloc[0]
    baseline_f1 = summary_df.loc[
        summary_df["condition"] == "original", "macro_f1"
    ].iloc[0]

    summary_df["accuracy_change_pp"] = (
        summary_df["accuracy"] - baseline_accuracy
    ) * 100
    summary_df["macro_f1_change_pp"] = (
        summary_df["macro_f1"] - baseline_f1
    ) * 100

    summary_df.to_csv(OUTPUT_DIR / "robustness_summary.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        OUTPUT_DIR / "robustness_predictions.csv", index=False
    )

    print("\n===== ROBUSTNESS SUMMARY =====")
    print(summary_df.round(4).to_string(index=False))
    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
