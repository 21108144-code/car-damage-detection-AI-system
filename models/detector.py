from ultralytics import YOLO
import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config.settings import settings

class DamageDetector:
    def __init__(self, weights_path=None):
        self.weights = weights_path if weights_path else settings.YOLO_WEIGHTS
        
        # Auto-detect and configure GPU
        if torch.cuda.is_available():
            self.device = 0  # Use first GPU (device 0)
            print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA Version: {torch.version.cuda}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            self.device = "cpu"
            print("⚠️ GPU not available, using CPU")
        
        print(f"Loading YOLO model from {self.weights} on device {self.device}...")
        try:
            self.model = YOLO(self.weights)
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            # Fallback to YOLOv11s if custom weights missing
            print("Falling back to yolo11s.pt...")
            self.model = YOLO("yolo11s.pt")
        
    def predict(self, image, conf=0.25, iou=0.45):
        """
        Runs detection on the image.
        Returns:
            boxes (list): List of bounding boxes [x1, y1, x2, y2]
            scores (list): Confidence scores
            class_ids (list): Class IDs
        """
        results = self.model.predict(image, conf=conf, iou=iou, device=self.device, verbose=False)
        
        boxes = []
        scores = []
        class_ids = []
        
        for result in results:
            for box in result.boxes:
                boxes.append(box.xyxy[0].cpu().numpy())
                scores.append(box.conf[0].cpu().numpy())
                class_ids.append(box.cls[0].cpu().numpy())
                
        return boxes, scores, class_ids

    def train(self, data_yaml, epochs=150, focused=False):
        # YOLOv11s can handle batch=8 on 4GB GPU with AMP
        print(f"Training YOLOv11 for {epochs} epochs with optimized parameters...")
        
        if focused:
            # Focused training: higher learning rate, more augmentation for difficult classes
            self.model.train(
                data=data_yaml, 
                epochs=epochs, 
                imgsz=640, 
                batch=8,     # Increased for YOLOv11
                workers=0, 
                device=self.device,
                amp=True,    # Enable automatic mixed precision
                patience=75, # More patience for 150 epochs
                lr0=0.02,    # Higher learning rate
                lrf=0.02,    # Higher final learning rate
                mosaic=1.0,  # Full mosaic augmentation
                mixup=0.1,   # Add mixup augmentation
                copy_paste=0.1,  # Add copy-paste augmentation
                degrees=10.0,    # More rotation
                translate=0.2,   # More translation
                scale=0.7,       # More scaling
                fliplr=0.5,      # Horizontal flip
                hsv_h=0.02,      # More hue variation
                hsv_s=0.8,       # More saturation variation
                hsv_v=0.5        # More value variation
            )
        else:
            self.model.train(
                data=data_yaml, 
                epochs=epochs, 
                imgsz=640, 
                batch=8,     # Increased batch size
                workers=0, 
                device=self.device,
                amp=True,    # Enable mixed precision training
                patience=75  # Increased patience
            )
