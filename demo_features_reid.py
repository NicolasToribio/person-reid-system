"""Feature extraction with proper Re-ID model"""
import torch
import torchreid
from PIL import Image
import numpy as np
from pathlib import Path
import time

img_dir = Path("results/images")
images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))

if len(images) == 0:
    print("✗ No images found")
    exit()

print(f"Found {len(images)} images")

# Load Re-ID model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Loading OSNet Re-ID model on {device}...")

model = torchreid.models.build_model(
    name='osnet_x1_0',
    num_classes=751,
    pretrained=True
)
model.eval().to(device)

# Use torchreid's transform
transform = torchreid.data.transforms.build_transforms(
    height=256, width=128,
    transforms=['random_flip', 'random_crop'],
    norm_mean=[0.485, 0.456, 0.406],
    norm_std=[0.229, 0.224, 0.225]
)

# Extract features
embeddings = []
names = []
times = []

for img_path in images:
    start = time.time()
    img = Image.open(img_path).convert('RGB')
    tensor = transform[1](img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        feat = model(tensor).squeeze().cpu().numpy()
        feat = feat / np.linalg.norm(feat)  # L2 normalize
    
    embeddings.append(feat)
    names.append(img_path.name)
    times.append((time.time() - start) * 1000)
    print(f"✓ {img_path.name}: {feat.shape[0]}-D, {times[-1]:.1f}ms")

embeddings = np.array(embeddings)

# Save
np.savez("results/embeddings.npz", embeddings=embeddings, names=names)

with open("results/feature_stats.txt", 'w') as f:
    f.write(f"Images: {len(embeddings)}\n")
    f.write(f"Embedding dim: {embeddings.shape[1]}\n")
    f.write(f"Avg time: {np.mean(times):.1f}ms\n")
    f.write(f"Model: OSNet (Re-ID pretrained)\n")

print(f"\n✅ Extracted {len(embeddings)} embeddings ({embeddings.shape[1]}-D)")
print("Next: python demo_similarity.py")