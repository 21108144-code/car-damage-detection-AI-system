"""Direct test of model on a single image to see all raw detections"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from ultralytics import YOLO
import cv2

# Load model
model_path = "runs/detect/train11/weights/best.pt"
model = YOLO(model_path)

print("=" * 70)
print("TESTING MODEL ON IMAGE")
print("=" * 70)

# Class names
class_names = [
    "damaged door", "damaged window", "damaged headlight", 
    "damaged mirror", "dent", "damaged hood", 
    "damaged bumper", "damaged wind shield"
]

# Find a test image
import glob
test_images = glob.glob("temp_gradio/*.jpg") + glob.glob("temp_gradio/*.png")

if test_images:
    test_img = test_images[0]
    print(f"\n✓ Testing image: {test_img}")
    
    # Test with very low confidence to see ALL detections
    print(f"\n--- Testing with conf=0.1 (very low) ---")
    results = model.predict(test_img, conf=0.1, iou=0.45, device=0, verbose=False)
    
    print(f"Total detections: {len(results[0].boxes)}")
    for i, box in enumerate(results[0].boxes):
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        bbox = box.xyxy[0].cpu().numpy()
        print(f"  {i+1}. {class_names[cls_id]}: {conf:.3f} - bbox: [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]")
    
    print(f"\n--- Testing with conf=0.25 (current setting) ---")
    results = model.predict(test_img, conf=0.25, iou=0.45, device=0, verbose=False)
    
    print(f"Total detections: {len(results[0].boxes)}")
    for i, box in enumerate(results[0].boxes):
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        bbox = box.xyxy[0].cpu().numpy()
        print(f"  {i+1}. {class_names[cls_id]}: {conf:.3f} - bbox: [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]")
    
    # Save visualization
    results = model.predict(test_img, conf=0.25, iou=0.45, device=0, save=True, project="test_output")
    print(f"\n✓ Visualization saved to: test_output/")
    
else:
    print("\n⚠ No test images found in temp_gradio/")
    print("Please run the Gradio app first and upload images")

print("\n" + "=" * 70)
