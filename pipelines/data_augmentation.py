"""
Advanced Data Augmentation Pipeline for Underrepresented Classes
Generates synthetic samples for damaged mirror, damaged bumper, and improves dent detection
"""

import os
import sys
import cv2
import numpy as np
import albumentations as A
from pathlib import Path
import shutil
from typing import List, Tuple, Dict
import random

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

class AdvancedAugmentor:
    """Advanced augmentation specifically for car damage detection"""
    
    def __init__(self, target_classes: List[int], augmentation_factor: int = 3):
        """
        Args:
            target_classes: List of class IDs to augment (e.g., [3, 6] for mirror and bumper)
            augmentation_factor: Number of augmented copies per original image
        """
        self.target_classes = target_classes
        self.augmentation_factor = augmentation_factor
        
        # Heavy augmentation pipeline for small classes
        self.heavy_augmentation = A.Compose([
            # Geometric transforms
            A.OneOf([
                A.Rotate(limit=20, p=1.0),
                A.Affine(scale=(0.8, 1.2), translate_percent=(-0.15, 0.15), rotate=(-15, 15), shear=(-10, 10), p=1.0),
                A.Perspective(scale=(0.05, 0.1), p=1.0),
            ], p=0.9),
            
            # Flip transforms
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            
            # Color/brightness transforms (important for detecting damage under different lighting)
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
                A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=30, p=1.0),
                A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=1.0),
            ], p=0.8),
            
            # Weather/environmental effects
            A.OneOf([
                A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, alpha_coef=0.1, p=1.0),
                A.RandomRain(slant_lower=-10, slant_upper=10, drop_length=10, drop_width=1, p=1.0),
                A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_lower=1, num_shadows_upper=2, p=1.0),
            ], p=0.4),
            
            # Noise and blur (simulates camera quality variations)
            A.OneOf([
                A.GaussNoise(var_limit=(10, 50), p=1.0),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MotionBlur(blur_limit=5, p=1.0),
            ], p=0.3),
            
            # Advanced transforms
            A.CLAHE(clip_limit=4.0, p=0.3),
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.3),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.3,
            min_area=100
        ))
        
        # Moderate augmentation for dent refinement (preserve subtle features)
        self.dent_augmentation = A.Compose([
            # Gentle geometric transforms (dents are subtle)
            A.OneOf([
                A.Rotate(limit=10, p=1.0),
                A.Affine(scale=(0.9, 1.1), translate_percent=(-0.1, 0.1), rotate=(-10, 10), p=1.0),
            ], p=0.7),
            
            A.HorizontalFlip(p=0.5),
            
            # Lighting is critical for dent visibility
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.3, p=1.0),
                A.CLAHE(clip_limit=3.0, p=1.0),
                A.Equalize(p=1.0),
            ], p=0.9),
            
            # Sharpen to enhance dent edges
            A.Sharpen(alpha=(0.3, 0.6), lightness=(0.7, 1.0), p=0.5),
            
            # Mild noise
            A.GaussNoise(var_limit=(5, 20), p=0.2),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_visibility=0.5,  # Higher visibility threshold for subtle features
            min_area=200
        ))
    
    def read_yolo_annotation(self, label_path: Path) -> List[Tuple[int, List[float]]]:
        """Read YOLO format annotations"""
        annotations = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        bbox = [float(x) for x in parts[1:5]]
                        annotations.append((class_id, bbox))
        return annotations
    
    def write_yolo_annotation(self, label_path: Path, annotations: List[Tuple[int, List[float]]]):
        """Write YOLO format annotations"""
        with open(label_path, 'w') as f:
            for class_id, bbox in annotations:
                f.write(f"{class_id} {' '.join(map(str, bbox))}\n")
    
    def has_target_class(self, annotations: List[Tuple[int, List[float]]]) -> bool:
        """Check if annotations contain any target class"""
        return any(class_id in self.target_classes for class_id, _ in annotations)
    
    def has_dent_class(self, annotations: List[Tuple[int, List[float]]]) -> bool:
        """Check if annotations contain dent class (4)"""
        return any(class_id == 4 for class_id, _ in annotations)
    
    def augment_image(self, image_path: Path, label_path: Path, output_dir: Path, is_dent: bool = False) -> int:
        """
        Augment a single image and create multiple variations
        
        Returns:
            Number of augmented samples created
        """
        # Read image
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Warning: Could not read image {image_path}")
            return 0
        
        # Read annotations
        annotations = self.read_yolo_annotation(label_path)
        if not annotations:
            print(f"Warning: No annotations found for {label_path}")
            return 0
        
        created_count = 0
        
        # Create augmented variations
        for i in range(self.augmentation_factor):
            try:
                # Prepare bboxes and labels for albumentations
                bboxes = [bbox for _, bbox in annotations]
                class_labels = [class_id for class_id, _ in annotations]
                
                # Apply appropriate augmentation
                if is_dent:
                    transformed = self.dent_augmentation(image=image, bboxes=bboxes, class_labels=class_labels)
                else:
                    transformed = self.heavy_augmentation(image=image, bboxes=bboxes, class_labels=class_labels)
                
                # Check if we have valid bboxes after transformation
                if len(transformed['bboxes']) == 0:
                    continue
                
                # Generate output filename
                stem = image_path.stem
                suffix = image_path.suffix
                aug_image_name = f"{stem}_aug{i}{suffix}"
                aug_label_name = f"{stem}_aug{i}.txt"
                
                # Save augmented image
                aug_image_path = output_dir / 'images' / aug_image_name
                cv2.imwrite(str(aug_image_path), transformed['image'])
                
                # Save augmented annotations
                aug_annotations = [(class_labels[j], list(transformed['bboxes'][j])) 
                                 for j in range(len(transformed['bboxes']))]
                aug_label_path = output_dir / 'labels' / aug_label_name
                self.write_yolo_annotation(aug_label_path, aug_annotations)
                
                created_count += 1
                
            except Exception as e:
                print(f"Warning: Augmentation failed for {image_path}: {e}")
                continue
        
        return created_count
    
    def augment_dataset(self, data_dir: Path):
        """
        Augment entire dataset focusing on target classes
        
        Args:
            data_dir: Root directory containing train/images and train/labels
        """
        train_images_dir = data_dir / 'train' / 'images'
        train_labels_dir = data_dir / 'train' / 'labels'
        
        # Create output directories
        aug_images_dir = data_dir / 'train' / 'images'
        aug_labels_dir = data_dir / 'train' / 'labels'
        aug_images_dir.mkdir(parents=True, exist_ok=True)
        aug_labels_dir.mkdir(parents=True, exist_ok=True)
        
        print("="*80)
        print("ADVANCED DATA AUGMENTATION FOR UNDERREPRESENTED CLASSES")
        print("="*80)
        print(f"Target classes for heavy augmentation: {self.target_classes}")
        print(f"Augmentation factor: {self.augmentation_factor}x")
        print(f"Dent class (4) will receive specialized augmentation")
        print("="*80)
        
        # Find all images with target classes
        target_class_images = []
        dent_images = []
        
        for label_file in train_labels_dir.glob('*.txt'):
            annotations = self.read_yolo_annotation(label_file)
            
            if self.has_target_class(annotations):
                image_name = label_file.stem + '.jpg'
                image_path = train_images_dir / image_name
                if not image_path.exists():
                    image_name = label_file.stem + '.png'
                    image_path = train_images_dir / image_name
                
                if image_path.exists():
                    target_class_images.append((image_path, label_file))
            
            if self.has_dent_class(annotations):
                image_name = label_file.stem + '.jpg'
                image_path = train_images_dir / image_name
                if not image_path.exists():
                    image_name = label_file.stem + '.png'
                    image_path = train_images_dir / image_name
                
                if image_path.exists():
                    dent_images.append((image_path, label_file))
        
        print(f"\nFound {len(target_class_images)} images with target classes (mirror/bumper)")
        print(f"Found {len(dent_images)} images with dent class")
        
        # Augment target class images (mirror, bumper)
        print("\n" + "="*80)
        print("AUGMENTING IMAGES WITH DAMAGED MIRROR AND DAMAGED BUMPER")
        print("="*80)
        created_target = 0
        for idx, (image_path, label_path) in enumerate(target_class_images, 1):
            print(f"Processing {idx}/{len(target_class_images)}: {image_path.name}...", end=' ')
            count = self.augment_image(image_path, label_path, data_dir / 'train', is_dent=False)
            created_target += count
            print(f"Created {count} variations")
        
        print(f"\nTotal augmented samples created for target classes: {created_target}")
        
        # Augment dent images with specialized pipeline
        print("\n" + "="*80)
        print("AUGMENTING IMAGES WITH DENTS (SPECIALIZED PIPELINE)")
        print("="*80)
        created_dent = 0
        for idx, (image_path, label_path) in enumerate(dent_images, 1):
            print(f"Processing {idx}/{len(dent_images)}: {image_path.name}...", end=' ')
            count = self.augment_image(image_path, label_path, data_dir / 'train', is_dent=True)
            created_dent += count
            print(f"Created {count} variations")
        
        print(f"\nTotal augmented samples created for dent class: {created_dent}")
        
        print("\n" + "="*80)
        print("AUGMENTATION COMPLETE!")
        print("="*80)
        print(f"Target classes (mirror/bumper): {created_target} new samples")
        print(f"Dent class: {created_dent} new samples")
        print(f"Total new samples: {created_target + created_dent}")
        print("="*80)


def analyze_annotations_quality(data_dir: Path):
    """Analyze annotation quality for dent class"""
    print("\n" + "="*80)
    print("DENT ANNOTATION QUALITY ANALYSIS")
    print("="*80)
    
    train_labels_dir = data_dir / 'train' / 'labels'
    
    dent_stats = {
        'total': 0,
        'small': 0,  # Area < 0.01 (1% of image)
        'medium': 0,  # Area 0.01 - 0.05
        'large': 0,  # Area > 0.05
        'aspect_ratios': []
    }
    
    for label_file in train_labels_dir.glob('*.txt'):
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5 and int(parts[0]) == 4:  # Dent class
                    dent_stats['total'] += 1
                    
                    # Calculate bbox area and aspect ratio
                    width = float(parts[3])
                    height = float(parts[4])
                    area = width * height
                    aspect_ratio = width / height if height > 0 else 0
                    
                    if area < 0.01:
                        dent_stats['small'] += 1
                    elif area < 0.05:
                        dent_stats['medium'] += 1
                    else:
                        dent_stats['large'] += 1
                    
                    dent_stats['aspect_ratios'].append(aspect_ratio)
    
    print(f"\nTotal dent annotations: {dent_stats['total']}")
    print(f"Small dents (< 1% of image): {dent_stats['small']} ({dent_stats['small']/dent_stats['total']*100:.1f}%)")
    print(f"Medium dents (1-5% of image): {dent_stats['medium']} ({dent_stats['medium']/dent_stats['total']*100:.1f}%)")
    print(f"Large dents (> 5% of image): {dent_stats['large']} ({dent_stats['large']/dent_stats['total']*100:.1f}%)")
    
    if dent_stats['aspect_ratios']:
        avg_aspect = np.mean(dent_stats['aspect_ratios'])
        print(f"\nAverage aspect ratio: {avg_aspect:.2f}")
        print(f"Aspect ratio range: {min(dent_stats['aspect_ratios']):.2f} - {max(dent_stats['aspect_ratios']):.2f}")
    
    print("\n" + "="*80)
    
    # Recommendations
    print("\nRECOMMENDATIONS:")
    if dent_stats['small'] > dent_stats['total'] * 0.3:
        print("⚠️  High proportion of small dents - consider:")
        print("   - Using higher resolution images")
        print("   - Cropping regions of interest before detection")
        print("   - Two-stage detection (region proposal + classification)")
    
    print("="*80)


def main():
    """Main execution"""
    data_dir = Path("data")
    
    # First, analyze annotation quality
    analyze_annotations_quality(data_dir)
    
    # Create augmentor for underrepresented classes
    # Class 3: damaged mirror (15 samples -> target 50+)
    # Class 6: damaged bumper (40 samples -> target 60+)
    print("\n\nStarting augmentation for damaged mirror and damaged bumper...")
    augmentor = AdvancedAugmentor(
        target_classes=[3, 6],  # Mirror and bumper
        augmentation_factor=3  # 3x augmentation
    )
    
    augmentor.augment_dataset(data_dir)
    
    # Verify new counts
    print("\n" + "="*80)
    print("VERIFYING NEW DATASET DISTRIBUTION")
    print("="*80)
    
    train_labels_dir = data_dir / 'train' / 'labels'
    class_counts = {i: 0 for i in range(8)}
    
    for label_file in train_labels_dir.glob('*.txt'):
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id = int(parts[0])
                    class_counts[class_id] += 1
    
    class_names = [
        "damaged door", "damaged window", "damaged headlight", "damaged mirror",
        "dent", "damaged hood", "damaged bumper", "damaged wind shield"
    ]
    
    print("\nNew class distribution (training set):")
    for class_id, count in class_counts.items():
        print(f"Class {class_id} ({class_names[class_id]}): {count} samples")
    
    print("="*80)


if __name__ == "__main__":
    main()
