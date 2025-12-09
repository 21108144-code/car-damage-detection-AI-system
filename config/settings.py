import os
from pathlib import Path

class Settings:
    # Paths
    BASE_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = BASE_DIR / "data"
    MODELS_DIR = BASE_DIR / "models"
    OUTPUT_DIR = BASE_DIR / "output"
    
    # Model Weights (Placeholders - User needs to download these)
    YOLO_WEIGHTS = BASE_DIR / "runs/detect/train11/weights/best.pt"  # Better performing model (62% mAP50)
    SAM_CHECKPOINT = MODELS_DIR / "sam2_hiera_large.pt"
    GROUNDING_DINO_CONFIG = MODELS_DIR / "GroundingDINO_SwinT_OGC.py"
    GROUNDING_DINO_CHECKPOINT = MODELS_DIR / "groundingdino_swint_ogc.pth"
    
    # Inference Settings
    IMAGE_SIZE = 640
    CONF_THRESHOLD = 0.20  # Very low to catch all possible detections
    IOU_THRESHOLD = 0.45  # Standard NMS threshold
    DEVICE = "cuda" # Auto-detects: CUDA > DirectML > CPU
    
    # Damage Categories
    DAMAGE_CLASSES = [
        "damaged door", "damaged window", "damaged headlight", 
        "damaged mirror", "dent", "damaged hood", 
        "damaged bumper", "damaged wind shield"
    ]

    def __init__(self):
        os.makedirs(self.DATA_DIR, exist_ok=True)
        os.makedirs(self.MODELS_DIR, exist_ok=True)
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)

settings = Settings()
