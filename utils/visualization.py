import cv2
import numpy as np
import matplotlib.pyplot as plt

def draw_detections(image, boxes, scores, class_ids, class_names):
    """
    Draws bounding boxes and labels on the image.
    """
    img_copy = image.copy()
    for box, score, cls_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = map(int, box)
        label = f"{class_names[int(cls_id)]}: {score:.2f}"
        
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(img_copy, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    return img_copy

def overlay_mask(image, mask, color=(0, 0, 255), alpha=0.5):
    """
    Overlays a binary mask on the image with transparency.
    """
    if np.sum(mask) == 0:
        return image.copy()
        
    img_copy = image.copy()
    
    # Create colored mask
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 0] = color
    
    # Blend using numpy
    mask_indices = mask > 0
    
    overlay_pixels = colored_mask[mask_indices].astype(float)
    background_pixels = image[mask_indices].astype(float)
    
    blended_pixels = background_pixels * (1 - alpha) + overlay_pixels * alpha
    
    img_copy[mask_indices] = blended_pixels.astype(np.uint8)
    
    return img_copy

def generate_heatmap(image, mask):
    """
    Generates a heatmap overlay based on the damage mask.
    """
    heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)
