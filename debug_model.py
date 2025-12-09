import os
import cv2
import sys
import glob
import random
from models.detector import DamageDetector

def debug():
    # Find a training image
    img_dir = "data/train/images"
    images = glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(os.path.join(img_dir, "*.png"))
    
    if not images:
        print("No training images found to test.")
        return

    # Pick a random one
    img_path = random.choice(images)
    print(f"Testing on training image: {img_path}")
    
    img = cv2.imread(img_path)
    if img is None:
        print("Failed to load image.")
        return

    detector = DamageDetector()
    
    # Try very low threshold
    print("Predicting with conf=0.05...")
    boxes, scores, class_ids = detector.predict(img, conf=0.05)
    
    print(f"Detections: {len(boxes)}")
    for i in range(len(boxes)):
        print(f" - Class: {class_ids[i]}, Score: {scores[i]}")

if __name__ == "__main__":
    debug()
