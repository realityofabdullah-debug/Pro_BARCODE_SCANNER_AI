"""
Custom YOLOv8 Barcode & QR Localization Training Pipeline
Run this script on Google Colab (with T4 GPU) or local GPU/CPU to train `best.pt`.
"""

import os
import shutil
from ultralytics import YOLO


def create_sample_dataset_yaml(dataset_dir: str = "barcode_dataset") -> str:
    """
    Creates a standard YOLO data.yaml configuration file.

    Expected folder structure:
      barcode_dataset/
        train/images/ , train/labels/
        valid/images/ , valid/labels/
    """
    os.makedirs(os.path.join(dataset_dir, "train", "images"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "train", "labels"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "valid", "images"), exist_ok=True)
    os.makedirs(os.path.join(dataset_dir, "valid", "labels"), exist_ok=True)

    yaml_path = os.path.join(dataset_dir, "data.yaml")
    yaml_content = f"""path: {os.path.abspath(dataset_dir)}
train: train/images
val: valid/images

nc: 2
names: ['barcode', 'qrcode']
"""
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    return yaml_path


def train_barcode_detector(
    data_yaml_path: str = "barcode_dataset/data.yaml",
    base_model: str = "yolov8n.pt",
    epochs: int = 40,
    imgsz: int = 640,
    batch_size: int = 16,
    output_model_path: str = "models/best.pt",
):
    """
    Trains a custom YOLOv8 model on your labeled barcode/QR dataset
    and exports the best weights to `models/best.pt`.
    """
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(
            f"Dataset YAML not found at '{data_yaml_path}'. "
            "Download a YOLO-format Barcode dataset (e.g. from Roboflow Universe or Kaggle) "
            "and place train/valid folders inside 'barcode_dataset/'."
        )

    model = YOLO(base_model)
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        project="runs/barcode_train",
        name="exp_v1",
        exist_ok=True,
    )

    trained_weights = os.path.join("runs", "barcode_train", "exp_v1", "weights", "best.pt")
    if os.path.exists(trained_weights):
        os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
        shutil.copy2(trained_weights, output_model_path)
        print(f"[SUCCESS] Trained model saved to: {output_model_path}")
    return results


if __name__ == "__main__":
    yaml_file = create_sample_dataset_yaml("barcode_dataset")
    print(f"Dataset template ready at: {yaml_file}")
    print("Place your labeled images & .txt annotations inside barcode_dataset/train and barcode_dataset/valid, then run train_barcode_detector().")
    