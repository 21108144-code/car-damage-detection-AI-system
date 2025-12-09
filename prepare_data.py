import os
import shutil
import glob
import random
from pathlib import Path

def prepare_data():
    source_dir = "temp_dataset_repo"
    dest_dir = "data"
    
    if not os.path.exists(source_dir):
        print(f"Source directory {source_dir} not found.")
        return

    # Create destination structure
    for split in ["train", "val"]:
        os.makedirs(os.path.join(dest_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(dest_dir, split, "labels"), exist_ok=True)

    # Find all images
    # Heuristic: look for jpg/png files recursively
    image_extensions = ["*.jpg", "*.jpeg", "*.png"]
    all_images = []
    for ext in image_extensions:
        all_images.extend(glob.glob(os.path.join(source_dir, "**", ext), recursive=True))
    
    print(f"Found {len(all_images)} images.")
    
    if len(all_images) == 0:
        print("No images found in the repo.")
        return

    # Shuffle and split
    random.shuffle(all_images)
    split_idx = int(len(all_images) * 0.8)
    train_images = all_images[:split_idx]
    val_images = all_images[split_idx:]
    
    def move_files(images, split):
        for img_path in images:
            # Find corresponding label
            # Assume label has same basename but .txt extension
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            parent_dir = os.path.dirname(img_path)
            
            # Look for label in same dir or a 'labels' sibling/child
            # Simple heuristic: look in same dir first
            label_path = os.path.join(parent_dir, base_name + ".txt")
            if not os.path.exists(label_path):
                # Try looking in a 'labels' folder parallel to 'images' if applicable
                # But for now, let's just search recursively for the txt file? No, too slow.
                # Let's try to find it in the same folder structure but replacing 'images' with 'labels'
                if "images" in parent_dir:
                    label_dir = parent_dir.replace("images", "labels")
                    label_path = os.path.join(label_dir, base_name + ".txt")
            
            if os.path.exists(label_path):
                shutil.copy(img_path, os.path.join(dest_dir, split, "images", os.path.basename(img_path)))
                shutil.copy(label_path, os.path.join(dest_dir, split, "labels", os.path.basename(label_path)))
            else:
                # If no label, maybe skip? or copy just image?
                # For training, we need labels.
                pass

    print("Moving training files...")
    move_files(train_images, "train")
    print("Moving validation files...")
    move_files(val_images, "val")
    
    print("Data preparation complete.")

if __name__ == "__main__":
    prepare_data()
