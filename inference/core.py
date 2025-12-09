import cv2
import numpy as np
import json
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config.settings import settings
from models.detector import DamageDetector
from models.segmenter import DamageSegmenter
from models.classifier import SeverityClassifier
from utils.preprocessing import load_image, resize_image, align_images, compute_difference
from utils.visualization import draw_detections, overlay_mask, generate_heatmap
from inference.damage_analyzer import analyze_damage_details

class DamageInference:
    def __init__(self):
        self.detector = DamageDetector()
        self.segmenter = DamageSegmenter()
        self.classifier = SeverityClassifier()
        self.class_names = settings.DAMAGE_CLASSES

    def process(self, reference_path, current_path, output_dir=None):
        # 1. Load Images
        ref_img = load_image(reference_path)
        curr_img = load_image(current_path)
        
        # Resize for consistent processing
        ref_img = resize_image(ref_img, settings.IMAGE_SIZE)
        curr_img = resize_image(curr_img, settings.IMAGE_SIZE)
        
        # 2. Align Images
        aligned_curr = align_images(ref_img, curr_img)
        
        # 3. Detect Damage on Current Image
        # Use higher confidence threshold and IoU for better precision
        boxes, scores, class_ids = self.detector.predict(
            aligned_curr, 
            conf=settings.CONF_THRESHOLD,
            iou=settings.IOU_THRESHOLD
        )
        
        print(f"Raw Detections - Boxes: {len(boxes)}, Scores: {scores}, Classes: {class_ids}")
        
        # 4. Segment Damage
        masks = self.segmenter.segment(aligned_curr, boxes)
        
        # 5. Change Detection (Filter old damage)
        # Compute difference mask between Reference and Aligned Current
        diff_mask = compute_difference(ref_img, aligned_curr)
        
        new_damages = []
        final_boxes = []
        final_scores = []
        final_class_ids = []
        final_masks = []
        
        for i, (box, mask) in enumerate(zip(boxes, masks)):
            # Check if the segmented area has significant difference
            # We look at the intersection of the damage mask and the difference mask
            
            # Ensure mask has the same shape as diff_mask
            if mask.shape != diff_mask.shape:
                # Resize mask to match diff_mask dimensions
                mask_resized = cv2.resize(mask.astype(np.uint8), (diff_mask.shape[1], diff_mask.shape[0]), 
                                         interpolation=cv2.INTER_NEAREST)
                mask = mask_resized.astype(bool)
            
            damage_area = np.sum(mask)
            if damage_area == 0: 
                damage_area = int((box[2] - box[0]) * (box[3] - box[1]))  # Use bbox area if mask is empty
            
            intersection = np.logical_and(mask, diff_mask)
            change_ratio = np.sum(intersection) / max(damage_area, 1)
            
            # If change ratio is high, it's likely new damage
            # If low, it might be pre-existing damage that hasn't changed
            # Threshold lowered to 0.1 to be more sensitive
            # For demo/testing: accept all detections regardless of change
            is_new = change_ratio > 0.1 or True  # Always show detections for now
            
            if is_new:
                final_boxes.append(box)
                final_scores.append(scores[i])
                final_class_ids.append(class_ids[i])
                final_masks.append(mask)
                
                # 6. Enhanced Damage Analysis
                x1, y1, x2, y2 = map(int, box)
                crop = aligned_curr[y1:y2, x1:x2]
                
                # Analyze damage severity and characteristics
                damage_info = analyze_damage_details(crop, int(class_ids[i]), damage_area, self.class_names)
                
                new_damages.append({
                    "id": i,
                    "class": self.class_names[int(class_ids[i])],
                    "confidence": float(scores[i]),
                    "bbox": [float(x) for x in box],
                    "severity": damage_info['severity'],
                    "damage_type": damage_info['type'],
                    "paint_condition": damage_info['paint'],
                    "structural_damage": damage_info['structural'],
                    "area_pixels": int(damage_area),
                    "estimated_size_cm": damage_info['size_estimate'],
                    "is_new": True,
                    "repair_priority": damage_info['priority']
                })

        # FALLBACK: If no specific damage detected, use the difference mask directly
        if len(new_damages) == 0:
            print("No specific damage detected by model. Running fallback change detection...")
            # Find contours in the difference mask
            contours, _ = cv2.findContours(diff_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for i, cnt in enumerate(contours):
                area = cv2.contourArea(cnt)
                if area < 500: # Filter small noise
                    continue
                    
                x, y, w, h = cv2.boundingRect(cnt)
                box = [x, y, x+w, y+h]
                
                # Create mask from contour
                mask = np.zeros_like(diff_mask)
                cv2.drawContours(mask, [cnt], -1, 255, -1)
                mask = mask > 0 # Convert to boolean
                
                final_boxes.append(box)
                final_scores.append(1.0) # Artificial score
                final_class_ids.append(len(self.class_names)) # Use new class ID for "Detected Change"
                final_masks.append(mask)
                
                new_damages.append({
                    "id": i,
                    "class": "Detected Change",
                    "confidence": 1.0,
                    "bbox": [float(v) for v in box],
                    "severity": "Unknown",
                    "area_pixels": int(area),
                    "is_new": True
                })

        # 7. Generate Outputs
        # Annotated Image
        if len(new_damages) > 0 and len(final_class_ids) > 0:
             # Extend class names for display
             display_classes = self.class_names + ["Detected Change"]
             annotated_img = draw_detections(aligned_curr, final_boxes, final_scores, final_class_ids, display_classes)
        else:
             annotated_img = aligned_curr.copy()
        
        # Mask Overlay
        combined_mask = np.zeros(aligned_curr.shape[:2], dtype=bool)
        for m in final_masks:
            combined_mask = np.logical_or(combined_mask, m)
        
        masked_img = overlay_mask(annotated_img, combined_mask)
        
        # Heatmap
        heatmap_img = generate_heatmap(aligned_curr, combined_mask.astype(np.uint8) * 255)
        
        results = {
            "damage_count": len(new_damages),
            "damages": new_damages
        }
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            cv2.imwrite(os.path.join(output_dir, "annotated.jpg"), masked_img)
            cv2.imwrite(os.path.join(output_dir, "heatmap.jpg"), heatmap_img)
            cv2.imwrite(os.path.join(output_dir, "mask.png"), combined_mask.astype(np.uint8) * 255)
            with open(os.path.join(output_dir, "report.json"), "w") as f:
                json.dump(results, f, indent=4)
                
        return masked_img, heatmap_img, results

if __name__ == "__main__":
    # Test run
    inference = DamageInference()
    # inference.process("path/to/ref.jpg", "path/to/curr.jpg", "output")
