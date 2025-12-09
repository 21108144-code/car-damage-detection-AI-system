import torch
from torch.utils.data import Dataset
import cv2
import os
import glob
import numpy as np

class CarDamageDataset(Dataset):
    def __init__(self, images_dir, labels_dir, transform=None):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.image_files = sorted(glob.glob(os.path.join(images_dir, "*.jpg")) + 
                                  glob.glob(os.path.join(images_dir, "*.png")))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        # Infer label path
        label_path = os.path.join(self.labels_dir, os.path.basename(img_path).replace(".jpg", ".txt").replace(".png", ".txt"))
        
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        boxes = []
        class_ids = []
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    class_id = int(parts[0])
                    # YOLO format: class x_center y_center width height (normalized)
                    x_c, y_c, w, h = map(float, parts[1:])
                    
                    # Convert to albumentations format: [x_min, y_min, x_max, y_max]
                    # But first we need pixel coords for some transforms, or keep normalized
                    # Albumentations supports yolo format directly if configured
                    boxes.append([x_c, y_c, w, h])
                    class_ids.append(class_id)
        
        if self.transform:
            transformed = self.transform(image=image, bboxes=boxes, class_labels=class_ids)
            image = transformed['image']
            boxes = transformed['bboxes']
            class_ids = transformed['class_labels']
            
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        return image, boxes, class_ids
