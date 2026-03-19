"""
Egg Detection - Inference Script
Run YOLOv5 inference on images, video, or live camera feed.
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).parent

# ── Egg class labels and display colors ──────────────────────────────────────
CLASS_NAMES  = ["white_egg", "brown_egg", "broken_egg"]
CLASS_COLORS = {
    "white_egg":  (255, 255, 255),
    "brown_egg":  (42,  95, 128),
    "broken_egg": (0,   0,  220),
}


def load_model(weights_path: str = "models/best.pt", conf_thresh: float = 0.45):
    """Load YOLOv5 model from local weights."""
    model = torch.hub.load(
        "ultralytics/yolov5",
        "custom",
        path=weights_path,
        force_reload=False,
    )
    model.conf = conf_thresh
    model.eval()
    return model


def draw_detections(frame: np.ndarray, results) -> tuple[np.ndarray, dict]:
    """Draw bounding boxes and return per-class counts."""
    counts = {cls: 0 for cls in CLASS_NAMES}
    preds  = results.pandas().xyxy[0]

    for _, row in preds.iterrows():
        x1, y1, x2, y2 = int(row.xmin), int(row.ymin), int(row.xmax), int(row.ymax)
        cls_name = row["name"]
        conf     = float(row["confidence"])
        color    = CLASS_COLORS.get(cls_name, (0, 255, 0))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        if cls_name in counts:
            counts[cls_name] += 1

    # Overlay summary count
    y_offset = 30
    for cls_name, count in counts.items():
        color = CLASS_COLORS.get(cls_name, (255, 255, 255))
        cv2.putText(frame, f"{cls_name}: {count}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        y_offset += 28

    return frame, counts


def run_on_images(source_dir: str, weights_path: str, output_dir: str = "outputs/detections"):
    """Run inference on a folder of images."""
    model  = load_model(weights_path)
    src    = Path(source_dir)
    out    = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    images = list(src.glob("*.jpg")) + list(src.glob("*.png"))
    print(f"🔍 Running inference on {len(images)} images...")

    total_counts = {cls: 0 for cls in CLASS_NAMES}

    for img_path in images:
        frame   = cv2.imread(str(img_path))
        results = model(frame)
        annotated, counts = draw_detections(frame.copy(), results)

        out_path = out / img_path.name
        cv2.imwrite(str(out_path), annotated)
        for cls, c in counts.items():
            total_counts[cls] += c
        print(f"  ✓ {img_path.name} → {counts}")

    print(f"\n📊 Total counts: {total_counts}")
    print(f"✅ Results saved to: {out}")


def run_live_camera(weights_path: str):
    """Real-time egg detection from webcam."""
    model = load_model(weights_path)
    cap   = cv2.VideoCapture(0)

    print("📹 Live camera feed started. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        annotated, counts = draw_detections(frame.copy(), results)

        ts = datetime.now().strftime("%H:%M:%S")
        cv2.putText(annotated, ts, (10, annotated.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Egg Segmentation - Live", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="YOLOv5 Egg Segmentation Inference")
    parser.add_argument("--source",  default="data/images/test", help="Image folder or 'camera'")
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--output",  default="outputs/detections")
    args = parser.parse_args()

    if args.source == "camera":
        run_live_camera(args.weights)
    else:
        run_on_images(args.source, args.weights, args.output)
