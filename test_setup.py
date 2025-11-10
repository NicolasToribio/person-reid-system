"""Quick setup test - 10 minutes"""
import sys
from pathlib import Path

print("Testing setup...\n")

# Test imports
try:
    import torch
    import cv2
    import numpy as np
    from PIL import Image
    print(f"✓ PyTorch {torch.__version__}")
    print(f"✓ OpenCV {cv2.__version__}")
    print(f"✓ NumPy {np.__version__}")
except ImportError as e:
    print(f"✗ Missing package: {e}")
    print("Run: pip install torch torchvision opencv-python numpy pillow")
    sys.exit(1)

# Test GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✓ Device: {device}")

# Test camera
cap = cv2.VideoCapture(0)
if cap.isOpened():
    ret, frame = cap.read()
    cap.release()
    if ret:
        print(f"✓ Camera works: {frame.shape}")
    else:
        print("⚠ Camera opened but no frames (OK if using images)")
else:
    print("⚠ No camera (OK if using images)")

# Create folders
Path("results/images").mkdir(parents=True, exist_ok=True)
Path("results/screenshots").mkdir(parents=True, exist_ok=True)
print("✓ Folders created")

print("\n✅ Setup complete! Run: python demo_detection.py")