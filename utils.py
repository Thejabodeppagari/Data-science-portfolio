"""
Utility functions for Egg Segmentation project.
"""

import os
import shutil
import random
from pathlib import Path


def split_dataset(
    images_dir: str,
    labels_dir: str,
    output_dir: str,
    train_ratio: float = 0.7,
    val_ratio:   float = 0.2,
    seed:        int   = 42,
):
    """
    Split annotated images into train/val/test folders.
    Expected structure:
        images_dir/  ← all .jpg/.png files
        labels_dir/  ← corresponding .txt YOLO annotation files
    """
    random.seed(seed)
    images = sorted(Path(images_dir).glob("*.jpg")) + sorted(Path(images_dir).glob("*.png"))
    random.shuffle(images)

    n           = len(images)
    n_train     = int(n * train_ratio)
    n_val       = int(n * val_ratio)
    splits      = {
        "train": images[:n_train],
        "val":   images[n_train:n_train + n_val],
        "test":  images[n_train + n_val:],
    }

    for split, files in splits.items():
        img_out = Path(output_dir) / "images" / split
        lbl_out = Path(output_dir) / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in files:
            shutil.copy(img_path, img_out / img_path.name)
            lbl_path = Path(labels_dir) / (img_path.stem + ".txt")
            if lbl_path.exists():
                shutil.copy(lbl_path, lbl_out / lbl_path.name)

        print(f"  {split:5s}: {len(files)} images → {img_out}")

    print(f"\n✅ Dataset split complete: {n_train} train | {n_val} val | {n - n_train - n_val} test")


def roboflow_download(api_key: str, workspace: str, project: str, version: int, output_dir: str = "data"):
    """Download dataset from Roboflow."""
    try:
        from roboflow import Roboflow
    except ImportError:
        print("⚠️  Install roboflow: pip install roboflow")
        return

    rf      = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project)
    dataset = project.version(version).download("yolov5", location=output_dir)
    print(f"✅ Dataset downloaded to: {dataset.location}")
    return dataset


def count_annotations(labels_dir: str):
    """Print class distribution from YOLO label files."""
    from collections import Counter
    class_names = ["white_egg", "brown_egg", "broken_egg"]
    counter     = Counter()

    for lbl_file in Path(labels_dir).rglob("*.txt"):
        with open(lbl_file) as f:
            for line in f:
                cls_id = int(line.split()[0])
                counter[cls_id] += 1

    print("Class distribution:")
    for cls_id, count in sorted(counter.items()):
        name = class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
        print(f"  [{cls_id}] {name}: {count}")
