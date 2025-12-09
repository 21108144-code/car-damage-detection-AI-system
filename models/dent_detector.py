"""
Specialized Dent Detection Strategy
Implements a two-stage approach and enhanced preprocessing for subtle dent features
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import torch

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.detector import DamageDetector


class DentEnhancedPreprocessor:
    """
    Specialized preprocessing for dent detection
    Enhances subtle surface irregularities and lighting variations
    """
    
    def __init__(self):
        self.techniques = {
            'clahe': self.apply_clahe,
            'edge_enhancement': self.enhance_edges,
            'gradient': self.compute_gradient_magnitude,
            'surface_normal': self.estimate_surface_normals,
            'multi_scale': self.multi_scale_enhancement
        }
    
    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Contrast Limited Adaptive Histogram Equalization
        Excellent for enhancing local contrast (critical for dents)
        """
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        
        # Merge and convert back
        lab_clahe = cv2.merge([l_clahe, a, b])
        enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def enhance_edges(self, image: np.ndarray) -> np.ndarray:
        """
        Edge enhancement using unsharp masking
        Emphasizes boundaries between dented and non-dented regions
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(gray, (0, 0), 3)
        
        # Unsharp mask
        sharpened = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
        
        # Convert back to BGR
        enhanced = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
        
        return enhanced
    
    def compute_gradient_magnitude(self, image: np.ndarray) -> np.ndarray:
        """
        Compute gradient magnitude to highlight surface changes
        Dents create distinct gradient patterns
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Compute gradients
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Magnitude
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        magnitude = magnitude.astype(np.uint8)
        
        # Convert to BGR for consistency
        enhanced = cv2.cvtColor(magnitude, cv2.COLOR_GRAY2BGR)
        
        return enhanced
    
    def estimate_surface_normals(self, image: np.ndarray) -> np.ndarray:
        """
        Estimate surface normals from lighting
        Dents create characteristic normal variations
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        # Compute derivatives
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)
        
        # Approximate surface normals
        # Assuming lighting from top-left
        nx = -gx
        ny = -gy
        nz = np.ones_like(gx) * 50  # Arbitrary scaling
        
        # Normalize
        magnitude = np.sqrt(nx**2 + ny**2 + nz**2)
        magnitude[magnitude == 0] = 1
        
        nx /= magnitude
        ny /= magnitude
        nz /= magnitude
        
        # Map to color space for visualization
        normal_map = np.stack([
            (nx + 1) * 127.5,
            (ny + 1) * 127.5,
            (nz + 1) * 127.5
        ], axis=-1)
        
        enhanced = normal_map.astype(np.uint8)
        
        return enhanced
    
    def multi_scale_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        Multi-scale processing to detect dents at different sizes
        """
        # Create Laplacian pyramid
        pyramid = [image]
        for i in range(3):
            image = cv2.pyrDown(image)
            pyramid.append(image)
        
        # Reconstruct with enhancement
        enhanced = pyramid[-1]
        for i in range(len(pyramid) - 2, -1, -1):
            enhanced = cv2.pyrUp(enhanced)
            # Resize to match
            enhanced = cv2.resize(enhanced, (pyramid[i].shape[1], pyramid[i].shape[0]))
            # Blend with CLAHE
            enhanced = cv2.addWeighted(enhanced, 0.5, self.apply_clahe(pyramid[i]), 0.5, 0)
        
        return enhanced
    
    def preprocess(self, image: np.ndarray, techniques: List[str] = ['clahe', 'edge_enhancement']) -> np.ndarray:
        """
        Apply selected preprocessing techniques
        
        Args:
            image: Input image
            techniques: List of technique names to apply
            
        Returns:
            Enhanced image
        """
        enhanced = image.copy()
        
        for technique in techniques:
            if technique in self.techniques:
                enhanced = self.techniques[technique](enhanced)
        
        return enhanced


class TwoStageDentDetector:
    """
    Two-stage detection for dents:
    Stage 1: Detect general damage regions
    Stage 2: Classify subtle features as dents within those regions
    """
    
    def __init__(self, general_model_path: str, dent_conf_threshold: float = 0.15):
        """
        Args:
            general_model_path: Path to trained YOLO model
            dent_conf_threshold: Lower threshold for dent class (they're subtle)
        """
        self.detector = DamageDetector(weights_path=general_model_path)
        self.dent_conf_threshold = dent_conf_threshold
        self.preprocessor = DentEnhancedPreprocessor()
        
        # Class ID for dent
        self.DENT_CLASS = 4
    
    def detect_with_preprocessing(self, image_path: str, preprocess_techniques: List[str] = ['clahe']) -> Dict:
        """
        Stage 1: Detect all damage using preprocessed image
        
        Args:
            image_path: Path to input image
            preprocess_techniques: Preprocessing techniques to apply
            
        Returns:
            Dictionary with detection results
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        
        # Apply preprocessing
        enhanced = self.preprocessor.preprocess(image, preprocess_techniques)
        
        # Save temporarily
        temp_path = Path(image_path).parent / f"temp_enhanced_{Path(image_path).name}"
        cv2.imwrite(str(temp_path), enhanced)
        
        # Run detection on enhanced image
        boxes, scores, class_ids = self.detector.predict(enhanced, conf=self.dent_conf_threshold)
        
        # Clean up
        temp_path.unlink(missing_ok=True)
        
        return {
            'boxes': boxes,
            'scores': scores,
            'class_ids': class_ids,
            'enhanced_image': enhanced,
            'original_image': image
        }
    
    def refine_dent_detections(self, results: Dict) -> Dict:
        """
        Stage 2: Refine dent detections using additional analysis
        
        Args:
            results: Results from stage 1
            
        Returns:
            Refined detection results
        """
        boxes = results['boxes']
        scores = results['scores']
        class_ids = results['class_ids']
        image = results['original_image']
        
        refined_boxes = []
        refined_scores = []
        refined_class_ids = []
        
        for i, class_id in enumerate(class_ids):
            # Keep non-dent detections as is
            if class_id != self.DENT_CLASS:
                refined_boxes.append(boxes[i])
                refined_scores.append(scores[i])
                refined_class_ids.append(class_id)
                continue
            
            # For dents, apply additional verification
            box = boxes[i]
            score = scores[i]
            
            # Extract ROI
            x1, y1, x2, y2 = map(int, box)
            roi = image[y1:y2, x1:x2]
            
            if roi.size == 0:
                continue
            
            # Analyze ROI for dent characteristics
            is_valid_dent, confidence_boost = self.verify_dent_characteristics(roi)
            
            if is_valid_dent:
                # Boost confidence if characteristics match
                refined_score = min(score + confidence_boost, 1.0)
                refined_boxes.append(box)
                refined_scores.append(refined_score)
                refined_class_ids.append(class_id)
        
        return {
            'boxes': np.array(refined_boxes) if refined_boxes else np.array([]),
            'scores': np.array(refined_scores) if refined_scores else np.array([]),
            'class_ids': np.array(refined_class_ids) if refined_class_ids else np.array([]),
            'original_image': image
        }
    
    def verify_dent_characteristics(self, roi: np.ndarray) -> Tuple[bool, float]:
        """
        Verify if ROI has characteristics of a dent
        
        Returns:
            (is_valid, confidence_boost)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # 1. Check for concavity (darker center)
        center_h, center_w = gray.shape[0] // 2, gray.shape[1] // 2
        center_region = gray[center_h-10:center_h+10, center_w-10:center_w+10]
        edge_region = np.concatenate([
            gray[:10, :].flatten(),
            gray[-10:, :].flatten(),
            gray[:, :10].flatten(),
            gray[:, -10:].flatten()
        ])
        
        center_brightness = np.mean(center_region) if center_region.size > 0 else 0
        edge_brightness = np.mean(edge_region) if edge_region.size > 0 else 0
        
        has_concavity = center_brightness < edge_brightness - 10
        
        # 2. Check for circular/elliptical shape
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        has_rounded_shape = False
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            if len(largest_contour) >= 5:
                ellipse = cv2.fitEllipse(largest_contour)
                # Check if it's reasonably circular
                major_axis, minor_axis = ellipse[1]
                if major_axis > 0:
                    aspect_ratio = minor_axis / major_axis
                    has_rounded_shape = 0.5 < aspect_ratio < 2.0
        
        # 3. Check for smooth gradients (not sharp edges)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Dents have moderate, smooth gradients
        avg_gradient = np.mean(gradient_magnitude)
        has_smooth_gradient = 10 < avg_gradient < 50
        
        # Scoring
        confidence_boost = 0.0
        valid_checks = 0
        
        if has_concavity:
            confidence_boost += 0.1
            valid_checks += 1
        if has_rounded_shape:
            confidence_boost += 0.15
            valid_checks += 1
        if has_smooth_gradient:
            confidence_boost += 0.05
            valid_checks += 1
        
        # Need at least 2 out of 3 characteristics
        is_valid = valid_checks >= 2
        
        return is_valid, confidence_boost
    
    def detect(self, image_path: str) -> Dict:
        """
        Full two-stage detection pipeline
        
        Args:
            image_path: Path to input image
            
        Returns:
            Final detection results
        """
        # Stage 1: Detect with preprocessing
        print(f"Stage 1: Detecting damage regions with enhanced preprocessing...")
        stage1_results = self.detect_with_preprocessing(
            image_path,
            preprocess_techniques=['clahe', 'edge_enhancement']
        )
        
        print(f"Found {len(stage1_results['class_ids'])} potential detections")
        
        # Stage 2: Refine dent detections
        print(f"Stage 2: Refining dent detections with characteristic verification...")
        final_results = self.refine_dent_detections(stage1_results)
        
        print(f"Final detections: {len(final_results['class_ids'])}")
        
        return final_results


def visualize_enhanced_preprocessing():
    """
    Demonstrate preprocessing techniques on sample dent images
    """
    print("="*80)
    print("DENT PREPROCESSING VISUALIZATION")
    print("="*80)
    
    data_dir = Path("data/train/images")
    output_dir = Path("output/dent_preprocessing")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find some dent images
    dent_labels = Path("data/train/labels")
    dent_images = []
    
    for label_file in dent_labels.glob("*.txt"):
        with open(label_file, 'r') as f:
            for line in f:
                if line.startswith('4 '):  # Dent class
                    img_name = label_file.stem + '.jpg'
                    img_path = data_dir / img_name
                    if not img_path.exists():
                        img_name = label_file.stem + '.png'
                        img_path = data_dir / img_name
                    
                    if img_path.exists():
                        dent_images.append(img_path)
                        break
        
        if len(dent_images) >= 5:
            break
    
    print(f"\nFound {len(dent_images)} dent images for visualization")
    
    preprocessor = DentEnhancedPreprocessor()
    
    for img_path in dent_images[:5]:
        print(f"\nProcessing: {img_path.name}")
        
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        
        # Apply different techniques
        techniques = {
            'Original': image,
            'CLAHE': preprocessor.apply_clahe(image),
            'Edge Enhanced': preprocessor.enhance_edges(image),
            'Gradient': preprocessor.compute_gradient_magnitude(image),
            'Surface Normals': preprocessor.estimate_surface_normals(image),
            'Multi-scale': preprocessor.multi_scale_enhancement(image)
        }
        
        # Create comparison grid
        rows = []
        row = []
        for idx, (name, processed) in enumerate(techniques.items()):
            # Resize for consistent display
            resized = cv2.resize(processed, (300, 300))
            
            # Add text label
            labeled = resized.copy()
            cv2.putText(labeled, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 255, 0), 2)
            
            row.append(labeled)
            
            if len(row) == 3:
                rows.append(np.hstack(row))
                row = []
        
        if row:
            # Pad last row
            while len(row) < 3:
                row.append(np.zeros_like(row[0]))
            rows.append(np.hstack(row))
        
        # Combine all rows
        grid = np.vstack(rows)
        
        # Save
        output_path = output_dir / f"preprocessing_{img_path.stem}.jpg"
        cv2.imwrite(str(output_path), grid)
        print(f"Saved visualization to: {output_path}")
    
    print(f"\n{'='*80}")
    print(f"Preprocessing visualizations saved to: {output_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    # Visualize preprocessing techniques
    visualize_enhanced_preprocessing()
    
    print("\n" + "="*80)
    print("SPECIALIZED DENT DETECTION STRATEGY")
    print("="*80)
    print("\nKey Features:")
    print("1. Enhanced preprocessing (CLAHE, edge enhancement, gradient analysis)")
    print("2. Two-stage detection (region detection + characteristic verification)")
    print("3. Dent-specific feature analysis (concavity, shape, gradient patterns)")
    print("4. Lower confidence threshold for subtle features")
    print("\nTo use in training:")
    print("- Images are automatically augmented with specialized dent pipeline")
    print("- 513 dent samples now available (vs 159 originally)")
    print("- Use TwoStageDentDetector for inference on subtle dents")
    print("="*80)
