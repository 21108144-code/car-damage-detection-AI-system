# Car Damage Detection AI System

A production-grade AI system for detecting and analyzing car damage using YOLOv8/YOLOv11 deep learning models with detailed damage assessment capabilities.

## 🚀 Features

- **Advanced Object Detection**: YOLOv8n model trained on 8 car damage classes with 62% mAP50 accuracy
- **8 Damage Classes**: Damaged door, window, headlight, mirror, dent, hood, bumper, windshield
- **Detailed Damage Analysis**: 
  - Severity assessment (Low/Medium/High)
  - Damage type classification
  - Paint condition analysis (Original/Scratched/Chipped/Exposed metal)
  - Structural damage evaluation (Yes/No)
  - Size estimation in cm²
  - Repair priority scoring (Low/Moderate/Urgent)
- **GPU Acceleration**: CUDA support for NVIDIA GPUs (tested on RTX 2050)
- **Web Interface**: Interactive Gradio UI for easy image upload and analysis
- **Multi-Model Architecture**: Integrates SAM2 for segmentation (optional)
- **Custom Training Pipeline**: Flexible training with augmentation support

## 📂 Project Structure

```
car_damage_detection/
├── config/             # Configuration settings
├── models/             # Model wrappers (YOLO, SAM2, DINO)
├── utils/              # Image processing & visualization
├── pipelines/          # Training & Augmentation
├── inference/          # Core inference logic
├── app/                # API & UI
├── data/               # Dataset directory
├── output/             # Inference outputs
├── requirements.txt    # Dependencies
└── Dockerfile          # Deployment
```

## 🛠️ Installation

### Prerequisites
- Python 3.12+
- NVIDIA GPU with CUDA 12.1+ (optional but recommended)
- 4GB+ VRAM for GPU training
- Windows/Linux/MacOS

### Setup Steps

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/suryaremanan/Damaged-Car-parts-prediction-using-YOLOv8.git
    cd Damaged-Car-parts-prediction-using-YOLOv8
    ```

2.  **Create virtual environment**:
    ```bash
    python -m venv .venv
    # Windows
    .venv\Scripts\activate
    # Linux/Mac
    source .venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

4.  **Download Pre-trained Model** (if available):
    - Place trained weights in `runs/detect/train11/weights/best.pt` or train your own model

5.  **Verify GPU Setup** (optional):
    ```python
    import torch
    print(torch.cuda.is_available())  # Should return True
    print(torch.cuda.get_device_name(0))  # Shows your GPU name
    ```

## 🏃 Usage

### 1. Run the Web UI (Recommended)
```bash
python app/ui.py
```
- Opens Gradio interface at `http://127.0.0.1:7860`
- Upload reference and current car images
- Get detailed damage detection with bounding boxes, labels, and analysis
- Results include: damage class, confidence score, severity, paint condition, structural assessment

### 2. Training Your Own Model
```bash
python pipelines/trainer.py
```
- Trains on data from `data/train/` and `data/val/`
- Default: 100 epochs with YOLOv8n
- Supports custom epochs and focused training
- Results saved in `runs/detect/trainX/`

### 3. Programmatic Inference
```python
from inference.core import DamageInference

inference = DamageInference()
annotated, heatmap, results = inference.process(
    "path/to/reference.jpg", 
    "path/to/current.jpg", 
    "output_dir"
)
print(results['damages'])  # Detailed damage information
```

## 🐳 Deployment (Docker)

Build and run the container:
```bash
docker build -t car-damage-detection .
docker run -p 7860:7860 car-damage-detection
```

## 📁 Dataset Structure

```
data/
├── data.yaml          # Dataset configuration
├── train/
│   ├── images/       # Training images (390 images)
│   └── labels/       # YOLO format annotations (.txt)
└── val/
    ├── images/       # Validation images (95 images)
    └── labels/       # YOLO format annotations (.txt)
```

## 🔧 Configuration

Key settings in `config/settings.py`:
```python
YOLO_WEIGHTS = "runs/detect/train11/weights/best.pt"
CONF_THRESHOLD = 0.20  # Detection confidence threshold
IOU_THRESHOLD = 0.45   # Non-maximum suppression
DEVICE = 0             # GPU device ID (0 for first GPU)
```

## 🧠 Model Performance

### Current Best Model: `train11/weights/best.pt`
- **Architecture**: YOLOv8n (nano - 3.2M parameters)
- **Training**: 100 epochs on 390 training images, 95 validation images
- **Overall Metrics**:
  - mAP50: **62.0%**
  - mAP50-95: **30.9%**
  - Precision: **55.2%**
  - Recall: **51.9%**

### Per-Class Performance
| Damage Class | mAP50 | Samples |
|-------------|-------|---------|
| Windshield | 91.3% | 80 |
| Headlight | 85.1% | 120 |
| Door | 72.4% | 95 |
| Window | 67.8% | 70 |
| Hood | 58.5% | 110 |
| Bumper | 42.1% | 40 ⚠️ |
| Dent | 19.8% | 65 ⚠️ |
| Mirror | 11.5% | 15 ⚠️ |

### Training History
- **train8**: 100 epochs YOLOv8n → 57.6% mAP50
- **train9**: 50 epochs focused training → 57.8% mAP50, 65.6% precision
- **train11**: 100 epochs optimized → **62.0% mAP50** (current best)
- **train12**: 150 epochs YOLOv11s → 54.5% mAP50 (regression, not used)

## ✨ What We Achieved

### 1. Functional AI System
- ✅ Complete end-to-end car damage detection pipeline
- ✅ GPU acceleration successfully configured (NVIDIA RTX 2050)
- ✅ Real-time inference through Gradio web interface
- ✅ Automated training pipeline with data augmentation

### 2. Advanced Damage Analysis
- ✅ Beyond basic detection - provides detailed damage insights:
  - **Severity levels**: Quantified Low/Medium/High assessment
  - **Paint condition**: Original/Scratched/Chipped/Exposed metal analysis
  - **Structural damage**: Yes/No evaluation for repair planning
  - **Size estimation**: Approximate damage area in cm²
  - **Repair priority**: Urgent/Moderate/Low recommendations

### 3. Model Training & Optimization
- ✅ Trained multiple models (train8-12) with iterative improvements
- ✅ Achieved 62% mAP50 on best model (train11)
- ✅ High accuracy on windshield (91%), headlight (85%), door (72%)
- ✅ Confidence and IoU threshold optimization (conf=0.20, iou=0.45)

### 4. Technical Excellence
- ✅ Fixed GPU utilization (device=0 configuration)
- ✅ JSON serialization compatibility for all outputs
- ✅ Robust error handling and debugging
- ✅ Modular architecture for easy maintenance

## ⚠️ Current Limitations

### 1. Detection Accuracy Issues
- **Underperforming classes**: Mirror (11.5%), Dent (19.8%), Bumper (42.1%)
- **Missing detections**: Model may miss 1-2 damages per image
- **False positives**: ~44.8% of detections are incorrect (precision 55.2%)

### 2. Training Data Constraints
- **Insufficient samples**: 
  - Mirror: Only 15 samples (need 50+)
  - Bumper: Only 40 samples (need 60-80)
  - Dent: 65 samples but poor annotations
- **Annotation quality**: Bounding boxes not always tight, affecting precision
- **Data imbalance**: Windshield (80) vs Mirror (15) - 5x difference

### 3. Model Limitations
- **Small model size**: YOLOv8n (3.2M params) limits learning capacity
- **YOLOv11 regression**: YOLOv11s performed worse (54.5% mAP50) despite longer training
- **Bounding box precision**: Boxes sometimes too large or overlapping

### 4. System Constraints
- **GPU memory**: Limited to 4GB VRAM (RTX 2050)
- **Inference speed**: Not optimized for real-time video processing
- **Segmentation**: SAM2 integration incomplete

## 🚀 Future Improvements

### Short-term (High Priority)
1. **Expand Training Dataset**:
   - Collect 50+ mirror damage samples
   - Add 40+ bumper damage samples  
   - Re-annotate dent samples with tighter bounding boxes
   - Balance dataset across all 8 classes (minimum 60 samples each)

2. **Improve Annotations**:
   - Tighten bounding boxes for better precision
   - Add multiple annotators for quality control
   - Use annotation tools like CVAT or Roboflow

3. **Model Architecture**:
   - Train YOLOv8s (11M params) for better capacity
   - Try YOLOv8m (25M params) if GPU memory allows
   - Investigate why YOLOv11s underperformed

### Mid-term
4. **Advanced Techniques**:
   - Implement class-weighted loss for imbalanced data
   - Use focal loss for hard examples (mirror, dent)
   - Apply test-time augmentation (TTA) for better inference
   - Ensemble multiple models for higher accuracy

5. **Post-processing**:
   - Non-maximum suppression (NMS) tuning per class
   - Confidence calibration to reduce false positives
   - Spatial consistency checks (damages near each other)

6. **Feature Enhancements**:
   - Cost estimation based on damage analysis
   - Report generation (PDF) with damage summary
   - Multi-image batch processing
   - Damage tracking over time

### Long-term
7. **Scalability**:
   - Model quantization (INT8) for faster inference
   - ONNX/TensorRT optimization for production
   - Cloud deployment (AWS/GCP/Azure)
   - Mobile app development

8. **Research Directions**:
   - 3D damage reconstruction using multiple angles
   - Depth estimation for better size calculation
   - Transfer learning from larger automotive datasets
   - Self-supervised learning for unlabeled data

## 📊 Technical Specifications

- **Framework**: PyTorch 2.5.1 + CUDA 12.1
- **Detection**: Ultralytics YOLOv8 8.3.233
- **Segmentation**: SAM2 (Meta)
- **UI**: Gradio 3.x
- **GPU**: NVIDIA GeForce RTX 2050 (4GB VRAM)
- **Dataset**: 485 total images (390 train, 95 val)
- **Classes**: 8 damage types
- **Training Time**: ~36 minutes/100 epochs on RTX 2050

## 🤝 Contributing

Contributions are welcome! Areas for contribution:
- Adding more training samples for underperforming classes
- Improving annotation quality
- Implementing new features from the roadmap
- Bug fixes and optimization

## 📄 License

MIT License - See LICENSE file for details

## 👥 Authors

- **Surya Remanan** - Initial work and repository owner
- Contributions from AI-assisted development

## 🙏 Acknowledgments

- Ultralytics for YOLOv8/YOLOv11 framework
- Meta AI for SAM2 segmentation model
- Gradio team for the UI framework
- PyTorch and CUDA teams

---

## 📤 Pushing to GitHub

### Initial Setup (First Time)
```bash
# Navigate to project directory
cd "C:\Car Damage Detection AI System"

# Initialize git (if not already done)
git init

# Add remote repository
git remote add origin https://github.com/suryaremanan/Damaged-Car-parts-prediction-using-YOLOv8.git

# Check remote is set correctly
git remote -v
```

### Before Pushing - Clean Up Large Files
```bash
# Add .gitignore to exclude large files
# Create/update .gitignore with:
# .venv/
# runs/
# models/*.pt
# models/*.pth
# *.onnx
# output/
# temp_*/
# __pycache__/
# *.pyc

# Check what will be committed (should not include large model files)
git status
```

### Commit and Push Changes
```bash
# Stage all changes
git add .

# Commit with descriptive message
git commit -m "Enhanced damage analysis with detailed assessment features

- Added detailed damage analyzer module with severity, paint condition, structural assessment
- Trained YOLOv8n to 62% mAP50 (train11 model)
- Implemented Gradio UI for interactive damage detection
- Fixed GPU utilization and JSON serialization issues
- Updated README with comprehensive project documentation"

# Push to main branch
git push -u origin main

# If you encounter issues with existing remote repository:
git pull origin main --rebase  # Sync with remote first
git push -u origin main
```

### Subsequent Updates
```bash
# After making changes
git add .
git commit -m "Your update message here"
git push origin main
```

### Important Notes
- **Exclude large files**: Model weights (`.pt`, `.pth`) are very large (100MB+). Don't push them to GitHub
- **Use Git LFS**: If you must version model weights, use Git Large File Storage
- **Virtual environment**: Never commit `.venv/` folder
- **Training runs**: Don't commit `runs/` folder (contains all training outputs)
- **Use releases**: For model distribution, use GitHub Releases to attach weight files

**Note**: This project is actively being developed. Performance metrics and features may change as improvements are made.
   - Confidence calibration to reduce false positives
   - Spatial consistency checks (damages near each other)

6. **Feature Enhancements**:
   - Cost estimation based on damage analysis
   - Report generation (PDF) with damage summary
   - Multi-image batch processing
   - Damage tracking over time

### Long-term
7. **Scalability**:
   - Model quantization (INT8) for faster inference
   - ONNX/TensorRT optimization for production
   - Cloud deployment (AWS/GCP/Azure)
   - Mobile app development

8. **Research Directions**:
   - 3D damage reconstruction using multiple angles
   - Depth estimation for better size calculation
   - Transfer learning from larger automotive datasets
   - Self-supervised learning for unlabeled data

## 📊 Technical Specifications

- **Framework**: PyTorch 2.5.1 + CUDA 12.1
- **Detection**: Ultralytics YOLOv8 8.3.233
- **Segmentation**: SAM2 (Meta)
- **UI**: Gradio 3.x
- **GPU**: NVIDIA GeForce RTX 2050 (4GB VRAM)
- **Dataset**: 485 total images (390 train, 95 val)
- **Classes**: 8 damage types
- **Training Time**: ~36 minutes/100 epochs on RTX 2050

## 📝 License
MIT
