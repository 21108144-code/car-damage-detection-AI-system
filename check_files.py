import os

files = [
    "models/yolov8n.pt",
    "models/sam2_hiera_large.pt",
    "models/GroundingDINO_SwinT_OGC.py",
    "models/groundingdino_swint_ogc.pth"
]

for f in files:
    if os.path.exists(f):
        size = os.path.getsize(f)
        print(f"{f}: {size} bytes")
        if size < 100000: # If small, print content
            try:
                with open(f, 'rb') as file:
                    print(f"Content of {f} (first 100 bytes):")
                    print(file.read(100))
            except:
                print(f"Could not read content of {f}")
    else:
        print(f"{f}: MISSING")
