import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from train_cnn import ParkingCNN


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed_data"
MODEL_PATH = ROOT / "outputs" / "cnn_final" / "final_model.pth"
PREDICTIONS_PATH = ROOT / "outputs" / "fair_model_comparison" / "oof_predictions.csv"
OUTPUT_DIR = ROOT / "outputs" / "gradcam_hard_cases"

IMAGE_WIDTH = 64
IMAGE_HEIGHT = 128

HARD_DATES = [
    "2012-11-06",
    "2012-11-07",
    "2012-10-30",
    "2012-10-23",
]


def load_model(device):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    model = ParkingCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    class_names = checkpoint.get(
        "class_names", ["empty", "occupied"]
    )

    print("Loaded checkpoint:", MODEL_PATH)
    print("Classes:", class_names)
    print("Device:", device)

    return model, class_names


def generate_gradcam(model, image_tensor, target_class):
    activations = []
    gradients = []

    target_layer = model.features[14]

    def forward_hook(module, inputs, output):
        activations.append(output)
        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        model.zero_grad(set_to_none=True)

        logits = model(image_tensor)
        logits[0, target_class].backward()

        activation = activations[0].detach()
        gradient = gradients[0].detach()

        weights = gradient.mean(dim=(2, 3), keepdim=True)

        cam = (weights * activation).sum(dim=1)
        cam = torch.relu(cam)[0].cpu().numpy()

        cam -= cam.min()

        if cam.max() > 0:
            cam /= cam.max()

        cam = cv2.resize(
            cam,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_LINEAR
        )

        return cam, logits.detach()

    finally:
        handle.remove()


def process_image(model, class_names, row, device, output_path):
    relative_path = Path(row["crop_path"])
    image_path = DATA_DIR / relative_path

    if not image_path.is_file():
        print("Missing image:", image_path)
        return None

    grayscale = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if grayscale is None:
        print("Could not read:", image_path)
        return None

    resized = cv2.resize(
        grayscale,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_AREA
    )

    normalized = resized.astype(np.float32) / 255.0

    image_tensor = torch.from_numpy(
        normalized[np.newaxis, np.newaxis, :, :]
    ).float().to(device)

    with torch.enable_grad():
        with torch.no_grad():
            logits = model(image_tensor)

        predicted_class = int(logits.argmax(dim=1).item())

        cam, logits = generate_gradcam(
            model,
            image_tensor,
            predicted_class
        )

    probabilities = torch.softmax(logits, dim=1)[0]
    confidence = float(probabilities[predicted_class].item())

    heatmap = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    original_color = cv2.cvtColor(
        resized,
        cv2.COLOR_GRAY2BGR
    )

    overlay = cv2.addWeighted(
        original_color,
        0.55,
        heatmap,
        0.45,
        0
    )

    comparison = np.hstack([
        original_color,
        overlay
    ])

    true_label = int(row["true_label"])
    true_name = class_names[true_label]
    predicted_name = class_names[predicted_class]

    title = (
        f"True: {true_name} | Pred: {predicted_name} "
        f"| Confidence: {confidence:.3f}"
    )

    comparison = cv2.copyMakeBorder(
        comparison,
        35, 5, 5, 5,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255)
    )

    cv2.putText(
        comparison,
        title,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        1,
        cv2.LINE_AA
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(str(output_path), comparison)

    return {
        "date": row["date"],
        "fold": row["fold"],
        "crop_path": row["crop_path"],
        "true_label": true_label,
        "predicted_label": predicted_class,
        "true_class": true_name,
        "predicted_class": predicted_name,
        "confidence": confidence,
        "correct": predicted_class == true_label,
        "gradcam_path": str(output_path.relative_to(ROOT))
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM visualizations for difficult parking crops."
    )

    parser.add_argument(
        "--per-date",
        type=int,
        default=6,
        help="Maximum incorrect predictions to visualize per date."
    )

    args = parser.parse_args()

    if args.per_date < 1:
        raise ValueError("--per-date must be at least 1.")

    device = torch.device("cpu")

    model, class_names = load_model(device)

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Predictions not found: {PREDICTIONS_PATH}"
        )

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required = {
        "model",
        "date",
        "fold",
        "crop_path",
        "true_label",
        "predicted_label",
        "correct"
    }

    missing = required - set(predictions.columns)

    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    hard_cases = predictions[
        (predictions["model"] == "Lightweight CNN")
        & (predictions["date"].astype(str).isin(HARD_DATES))
        & (~predictions["correct"].astype(str).str.lower().isin(
            ["true", "1"]
        ))
    ].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print("\nGenerating Grad-CAM visualizations...")

    for date in HARD_DATES:
        date_cases = hard_cases[
            hard_cases["date"].astype(str) == date
        ].head(args.per_date)

        print(f"\n{date}: {len(date_cases)} images")

        for index, (_, row) in enumerate(date_cases.iterrows(), 1):
            filename = Path(row["crop_path"]).stem

            output_path = (
                OUTPUT_DIR
                / date
                / f"{index:02d}_{filename}_gradcam.png"
            )

            result = process_image(
                model,
                class_names,
                row,
                device,
                output_path
            )

            if result is not None:
                results.append(result)
                print("Saved:", output_path)

    if results:
        report = pd.DataFrame(results)

        report_path = OUTPUT_DIR / "gradcam_report.csv"
        report.to_csv(report_path, index=False)

        print("\nCompleted successfully.")
        print("Images generated:", len(results))
        print("Report:", report_path)
        print("Output directory:", OUTPUT_DIR)
    else:
        print("\nNo visualizations were generated.")


if __name__ == "__main__":
    main()
