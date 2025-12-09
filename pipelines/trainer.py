import sys
import os
import torch
from torch.utils.data import DataLoader

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.detector import DamageDetector
from pipelines.dataset import CarDamageDataset
from pipelines.augmentations import get_train_transforms

def train_model():
    # Paths
    train_images = "data/train/images"
    train_labels = "data/train/labels"
    
    # Check if data exists
    if not os.path.exists(train_images):
        print(f"Data directory {train_images} not found. Please populate data.")
        return

    # Initialize Model - YOLOv11s (small) for better accuracy than nano
    print("Initializing YOLOv11s model (larger than nano for better accuracy)...")
    detector = DamageDetector(weights_path="yolo11s.pt")
    
    # For YOLO, we typically use the CLI or the .train() method with a YAML file
    # Creating a data.yaml dynamically
    data_yaml_content = f"""path: {os.path.abspath('data')}
train: train/images
val: val/images

nc: 8
names: ["damaged door", "damaged window", "damaged headlight", "damaged mirror", "dent", "damaged hood", "damaged bumper", "damaged wind shield"]
"""
    
    with open("data/data.yaml", "w") as f:
        f.write(data_yaml_content)
        
    print("Starting training with 150 epochs for better convergence...")
    # Use absolute path for data.yaml to avoid issues
    data_path = os.path.abspath("data/data.yaml")
    # Force device=0 for GPU, 150 epochs for better training
    detector.train(data_yaml=data_path, epochs=150)
    print("Training complete.")

if __name__ == "__main__":
    train_model()
