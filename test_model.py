"""Test script to verify the trained model is working correctly"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from ultralytics import YOLO
import cv2
import torch

print("=" * 60)
print("TESTING TRAINED MODEL")
print("=" * 60)

# Check CUDA
print(f"\n✓ CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")

# Load the trained model
model_path = "runs/detect/train11/weights/best.pt"
print(f"\n✓ Loading model from: {model_path}")

try:
    model = YOLO(model_path)
    print(f"✓ Model loaded successfully!")
    
    # Check model classes
    print(f"\n✓ Model trained on {len(model.names)} classes:")
    for idx, name in model.names.items():
        print(f"   [{idx}] {name}")
    
    # Test on a training image
    test_image = "data/train/images/1.txt"  # Will try to find an actual image
    
    # Find first available image
    import glob
    train_images = glob.glob("data/train/images/*.jpg") + glob.glob("data/train/images/*.png")
    
    if train_images:
        test_image = train_images[0]
        print(f"\n✓ Testing on image: {test_image}")
        
        results = model.predict(test_image, conf=0.25, device=0, verbose=False)
        
        print(f"\n✓ Detection Results:")
        print(f"   Total detections: {len(results[0].boxes)}")
        
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = model.names[cls_id]
            print(f"   - {cls_name}: {conf:.2f}")
        
        if len(results[0].boxes) == 0:
            print("   No objects detected (this might be normal if confidence threshold is high)")
    else:
        print("\n⚠ No training images found to test")
    
    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)
    
except Exception as e:
    print(f"\n✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
