import torch
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config.settings import settings

# Placeholder for SAM2 imports - assuming sam2 library is installed
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
except ImportError:
    print("SAM2 library not found. Please install it.")
    # Mock classes for development if library is missing
    class SAM2ImagePredictor:
        def __init__(self, model): pass
        def set_image(self, image): pass
        def predict(self, point_coords=None, point_labels=None, box=None, multimask_output=True):
            return np.zeros((1, 100, 100)), np.array([0.9]), np.zeros((1, 100, 100))
    def build_sam2(config, checkpoint, **kwargs): return None

class DamageSegmenter:
    def __init__(self, checkpoint_path=None, config_path="sam2_hiera_l.yaml"):
        self.checkpoint = checkpoint_path if checkpoint_path else settings.SAM_CHECKPOINT
        self.device = settings.DEVICE if torch.cuda.is_available() else "cpu"
        self.config_path = config_path
        
        print(f"Loading SAM2 model from {self.checkpoint}...")
        # In a real scenario, we would need the config file. 
        # For this implementation, we assume the user has set up SAM2 correctly.
        try:
            self.model = build_sam2(self.config_path, self.checkpoint, device=self.device)
            self.predictor = SAM2ImagePredictor(self.model)
        except Exception as e:
            print(f"Warning: Could not load SAM2 model: {e}")
            self.predictor = SAM2ImagePredictor(None)

    def segment(self, image, boxes=None):
        """
        Generates masks for the given bounding boxes.
        """
        self.predictor.set_image(image)
        
        masks = []
        if boxes is not None and len(boxes) > 0:
            # SAM2 expects boxes in a specific format, usually [x1, y1, x2, y2]
            # We process each box individually or in batch if supported
            for box in boxes:
                # box needs to be np array
                box_np = np.array(box)[None, :]
                mask, score, _ = self.predictor.predict(
                    point_coords=None,
                    point_labels=None,
                    box=box_np,
                    multimask_output=False
                )
                masks.append(mask[0]) # Take the best mask
        
        return masks
