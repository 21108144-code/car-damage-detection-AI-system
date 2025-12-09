# Model Improvement Recommendations

## Current Issue
The model is missing detections for:
- Damaged bumper
- Second headlight
- Other damage types

## Root Cause
Your current model (train11, 62% mAP50) has low performance on certain classes:
- Damaged bumper: ~42% mAP50
- Damaged mirror: ~11% mAP50  
- Dent: ~20% mAP50

## Solutions

### Option 1: Retrain with More Data (RECOMMENDED)
You need more training samples for underperforming classes:

1. **Collect more images**:
   - Damaged bumper: Need 60-80 samples (currently ~40)
   - Damaged mirror: Need 50+ samples (currently ~15)
   - Damaged headlight: Add variety in angles/lighting

2. **Improve annotations**:
   - Make bounding boxes tighter around actual damage
   - Ensure boxes only cover the damaged part, not entire car section
   - Use tools like LabelImg or Roboflow for precise annotations

3. **Retrain for more epochs**:
   ```bash
   # Run training for 150-200 epochs
   python pipelines/trainer.py
   # (Update trainer.py to set epochs=150)
   ```

### Option 2: Use Lower Confidence Threshold (TEMPORARY FIX)
Currently set to 0.25. Can try 0.20 for more detections, but will increase false positives.

Edit `config/settings.py`:
```python
CONF_THRESHOLD = 0.20  # Very permissive
```

### Option 3: Data Augmentation
The focused training we did helped, but more aggressive augmentation needed:
- More rotation variations
- Brightness/contrast adjustments  
- Simulated damage overlays

### Option 4: Use Larger Model
Current: yolov8n.pt (nano - 3M parameters)
Upgrade to: yolov8s.pt or yolov8m.pt for better accuracy

Edit `pipelines/trainer.py` to use `yolov8s.pt` as base model.

## Quick Action
For immediate improvement, lower threshold to 0.20:
