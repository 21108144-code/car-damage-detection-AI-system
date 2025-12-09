"""
Retrain model with augmented dataset
Focuses on improved detection for mirror, bumper, and dent classes
"""

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.detector import DamageDetector


def train_with_augmented_data():
    """
    Train model with newly augmented dataset
    """
    print("="*80)
    print("TRAINING WITH AUGMENTED DATASET")
    print("="*80)
    print("\nDataset improvements:")
    print("  - Damaged Mirror: 12 → 45 samples (+275% increase)")
    print("  - Damaged Bumper: 31 → 104 samples (+235% increase)")
    print("  - Dent: 137 → 513 samples (+274% increase)")
    print("\nTotal training samples: ~1203 (vs ~390 originally)")
    print("="*80 + "\n")
    
    # Initialize detector with best model from focused training
    print("Loading best model from previous training as starting point...")
    detector = DamageDetector(weights_path="runs/detect/train9/weights/best.pt")
    
    # Data configuration
    data_yaml = Path("data/data.yaml").absolute()
    
    print("\nStarting training with augmented dataset...")
    print("Training configuration:")
    print("  - Epochs: 100")
    print("  - Batch size: 4")
    print("  - Workers: 0")
    print("  - Device: CUDA (NVIDIA RTX 2050)")
    print("  - Augmentation: Moderate (balanced for augmented data)")
    print("\n" + "="*80 + "\n")
    
    # Train with moderate augmentation (data already heavily augmented)
    results = detector.train(
        data_yaml=str(data_yaml),
        epochs=100,
        focused=False  # Use standard augmentation (data already augmented)
    )
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"\nNew model saved to: runs/detect/train10/weights/best.pt")
    print(f"\nExpected improvements:")
    print("  ✅ Damaged Mirror: Should improve from 4.84% mAP50")
    print("  ✅ Damaged Bumper: Should improve from 36.0% mAP50")
    print("  ✅ Dent: Should improve from 14.8% mAP50 with better feature learning")
    print("="*80)
    
    return results


if __name__ == "__main__":
    train_with_augmented_data()
