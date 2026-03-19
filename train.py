"""
Egg Segmentation - YOLOv5 Training Script
Poultry Industry | INNODATATICS | Apr–May 2023
"""

import subprocess
import sys
from pathlib import Path
import yaml

BASE_DIR  = Path(__file__).parent
DATA_YAML = BASE_DIR / "data.yaml"


def create_data_yaml():
    """Create the YOLOv5 dataset config file."""
    config = {
        "path": str(BASE_DIR / "data"),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    3,                                  # number of classes
        "names": ["white_egg", "brown_egg", "broken_egg"],
    }
    with open(DATA_YAML, "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"✅ data.yaml written → {DATA_YAML}")


def train(
    weights:  str = "yolov5s.pt",
    epochs:   int = 100,
    imgsz:    int = 640,
    batch:    int = 16,
    project:  str = "outputs",
    name:     str = "egg_segmentation",
):
    """Launch YOLOv5 training."""
    create_data_yaml()

    cmd = [
        sys.executable, "-m", "yolov5.train",
        "--weights", weights,
        "--data",    str(DATA_YAML),
        "--epochs",  str(epochs),
        "--imgsz",   str(imgsz),
        "--batch",   str(batch),
        "--project", str(BASE_DIR / project),
        "--name",    name,
        "--cache",
    ]
    print("🚀 Starting YOLOv5 training...")
    print("   Command:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"\n✅ Training complete! Best weights saved to outputs/{name}/weights/best.pt")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train YOLOv5 for egg segmentation")
    parser.add_argument("--weights", default="yolov5s.pt")
    parser.add_argument("--epochs",  type=int, default=100)
    parser.add_argument("--imgsz",   type=int, default=640)
    parser.add_argument("--batch",   type=int, default=16)
    args = parser.parse_args()

    train(
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
