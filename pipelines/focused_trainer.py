import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.detector import DamageDetector

def focused_training():
    """
    Focused training on the previously trained model to improve underperforming classes:
    - Class 3 (damaged mirror): 11.2% mAP50 - very low samples (15 total)
    - Class 4 (dent): 20.2% mAP50 - despite having 159 samples
    - Class 6 (damaged bumper): 42.3% mAP50 - low samples (40 total)
    """
    
    print("\n" + "="*80)
    print("FOCUSED TRAINING FOR UNDERPERFORMING CLASSES")
    print("="*80)
    print("Target classes:")
    print("  - Class 3 (damaged mirror): 11.2% → Target: 40%+")
    print("  - Class 4 (dent): 20.2% → Target: 50%+")
    print("  - Class 6 (damaged bumper): 42.3% → Target: 60%+")
    print("="*80 + "\n")
    
    # Load the best model from previous training
    best_model_path = "runs/detect/train8/weights/best.pt"
    
    if not os.path.exists(best_model_path):
        print(f"Error: Best model not found at {best_model_path}")
        print("Please run the main training first.")
        return
    
    # Initialize detector with the best weights
    print(f"Loading best model from: {best_model_path}")
    detector = DamageDetector(weights_path=best_model_path)
    
    # Data path
    data_path = os.path.abspath("data/data.yaml")
    
    print("\nStarting focused training with aggressive augmentation...")
    print("Training settings:")
    print("  - Epochs: 50 (additional)")
    print("  - Learning rate: 0.02 (higher)")
    print("  - Augmentation: Aggressive (mosaic, mixup, copy-paste)")
    print("  - Batch size: 4")
    print("  - Device: GPU (CUDA)")
    print("\n" + "="*80 + "\n")
    
    # Run focused training
    detector.train(data_yaml=data_path, epochs=50, focused=True)
    
    print("\n" + "="*80)
    print("FOCUSED TRAINING COMPLETE!")
    print("="*80)
    print("New model saved to: runs/detect/train9/weights/best.pt")
    print("Compare with previous training: runs/detect/train8/weights/best.pt")
    print("="*80 + "\n")

if __name__ == "__main__":
    focused_training()
