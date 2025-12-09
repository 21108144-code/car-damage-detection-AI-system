"""Enhanced damage analysis module for detailed damage assessment"""
import cv2
import numpy as np

def analyze_damage_details(crop, class_id, area_pixels, class_names=None):
    """
    Analyze damage characteristics in detail including:
    - Severity level
    - Damage type
    - Paint condition
    - Structural damage assessment
    - Size estimation
    - Repair priority
    """
    if crop.size == 0:
        return {
            'severity': 'Unknown',
            'type': 'Unknown',
            'paint': 'Unknown',
            'structural': 'Unknown',
            'size_estimate': 'Unknown',
            'priority': 'Low'
        }
    
    # Convert to different color spaces for analysis
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    
    # Paint condition analysis based on color variance
    color_std = np.std(crop, axis=(0, 1)).mean()
    avg_brightness = np.mean(gray)
    
    # Paint condition classification
    if color_std < 20:
        paint_condition = "✓ Original paint - minimal damage"
    elif color_std < 40:
        paint_condition = "⚠ Minor scratches on paint surface"
    elif avg_brightness > 150:
        paint_condition = "⚠ Paint chipped - primer layer exposed"
    else:
        paint_condition = "✗ Severe damage - bare metal exposed"
    
    # Size estimation (rough approximation)
    size_cm2 = area_pixels * 0.05  # Approximate: 1px ≈ 0.05cm²
    if size_cm2 < 50:
        size_estimate = f"Small (~{size_cm2:.0f} cm²)"
    elif size_cm2 < 200:
        size_estimate = f"Medium (~{size_cm2:.0f} cm²)"
    else:
        size_estimate = f"Large (~{size_cm2:.0f} cm²)"
    
    # Severity and priority based on area and damage class
    if area_pixels > 10000 or int(class_id) in [4, 6]:  # Large area or dent/bumper
        severity = "HIGH"
        priority = "URGENT"
    elif area_pixels > 5000:
        severity = "MEDIUM"
        priority = "MODERATE"
    else:
        severity = "LOW"
        priority = "LOW"
    
    # Damage type classification based on detected class
    class_names = [
        "damaged door", "damaged window", "damaged headlight", 
        "damaged mirror", "dent", "damaged hood", 
        "damaged bumper", "damaged wind shield"
    ]
    damage_class = class_names[int(class_id)]
    
    # Detailed type determination
    if "dent" in damage_class:
        damage_type = "Impact Dent - Structural deformation detected"
        structural = "Yes"
    elif "window" in damage_class or "wind shield" in damage_class:
        damage_type = "Glass Damage - Crack or shatter present"
        structural = "Yes"
    elif "headlight" in damage_class:
        damage_type = "Headlight Damage - Component replacement required"
        structural = "No"
    elif "mirror" in damage_class:
        damage_type = "Side Mirror Damage - Component replacement needed"
        structural = "No"
    elif "bumper" in damage_class:
        damage_type = "Bumper Damage - Structural assessment needed"
        structural = "Yes" if np.std(gray) > 50 else "No"
    elif "hood" in damage_class:
        damage_type = "Hood Damage - Body panel affected"
        structural = "Yes" if np.std(gray) > 50 else "No"
    elif "door" in damage_class:
        damage_type = "Door Panel Damage - Body work required"
        structural = "Yes" if np.std(gray) > 50 else "No"
    else:
        damage_type = "Body Panel Damage - Assessment required"
        structural = "Yes" if np.std(gray) > 50 else "No"
    
    return {
        'severity': severity,
        'type': damage_type,
        'paint': paint_condition,
        'structural': structural,
        'size_estimate': size_estimate,
        'priority': priority
    }
