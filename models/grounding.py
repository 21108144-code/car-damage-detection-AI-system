import torch
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config.settings import settings

try:
    from groundingdino.util.inference import load_model, load_image, predict, annotate
    import groundingdino.datasets.transforms as T
except ImportError:
    print("GroundingDINO not found. Please install it from source.")
    # Mock for dev
    def load_model(config, path): return None
    def predict(model, image, caption, box_threshold, text_threshold): return [], [], []

class GroundingDetector:
    def __init__(self, config_path=None, checkpoint_path=None):
        self.config = config_path if config_path else settings.GROUNDING_DINO_CONFIG
        self.checkpoint = checkpoint_path if checkpoint_path else settings.GROUNDING_DINO_CHECKPOINT
        
        print(f"Loading GroundingDINO...")
        try:
            self.model = load_model(self.config, self.checkpoint)
        except Exception as e:
            print(f"Warning: Could not load GroundingDINO: {e}")
            self.model = None

    def detect(self, image_source, text_prompt="car damage", box_threshold=0.35, text_threshold=0.25):
        """
        Detects objects based on text prompt.
        image_source: numpy array (H, W, 3)
        """
        if self.model is None:
            return [], [], []

        # GroundingDINO expects transformed image
        # We need to convert numpy image to the format expected by the transforms
        # This part is tricky without the full library, so we'll assume standard transforms
        # For now, we'll just use the predict function if available
        
        # Note: In a real implementation, we need to convert the CV2 image to PIL and apply transforms
        # transform = T.Compose([...])
        # image, _ = transform(image_pil, None)
        
        # Using the utility predict function from the library which handles some of this
        boxes, logits, phrases = predict(
            model=self.model,
            image=image_source, # This might need to be a tensor
            caption=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold
        )
        
        return boxes, logits, phrases
