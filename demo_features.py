"""Feature extraction - 30 minutes. Need 4-6 images in results/images/"""
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from pathlib import Path
import time

# Check for images
img_dir = Path("results/images")
images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))

if len(images) == 0:
    print("✗ No images in results/images/")
    print("Add 4-6 images (3 of you, 3 of friend) and rerun")
    
    # Quick capture option
    import cv2
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        print("\nQuick capture mode - Press S to save, Q when done")
        count = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            cv2.putText(frame, f"Images: {count} - Press S to save", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Capture", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                count += 1
                cv2.imwrite(f"results/images/person_{count}.jpg", frame)
                print(f"Saved {count}")
                images.append(Path(f"results/images/person_{count}.jpg"))
            elif key == ord('q') and count >= 4:
                break
        cap.release()
        cv2.destroyAllWindows()
    else:
        exit()

print(f"Found {len(images)} images")

# Load ResNet-50
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Loading ResNet-50 on {device}...")

model = models.resnet50(pretrained=True)
model = torch.nn.Sequential(*list(model.children())[:-1])
model.eval().to(device)

transform = transforms.Compose([
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Extract
embeddings = []
names = []
times = []

for img_path in images:
    start = time.time()
    img = Image.open(img_path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        feat = model(tensor).squeeze().cpu().numpy()
        
        # Reduce to 128-D
        if feat.shape[0] > 128:
            chunk = feat.shape[0] // 128
            feat = np.array([feat[i*chunk:(i+1)*chunk].mean() for i in range(128)])
        
        # Normalize
        feat = feat / np.linalg.norm(feat)
    
    embeddings.append(feat)
    names.append(img_path.name)
    times.append((time.time() - start) * 1000)
    print(f"✓ {img_path.name}: {times[-1]:.1f}ms")

embeddings = np.array(embeddings)

# Save
np.savez("results/embeddings.npz", embeddings=embeddings, names=names)

with open("results/feature_stats.txt", 'w') as f:
    f.write(f"Images: {len(embeddings)}\n")
    f.write(f"Embedding dim: 128\n")
    f.write(f"Avg time: {np.mean(times):.1f}ms\n")
    f.write(f"Model: ResNet-50\n")

print(f"\n✅ Extracted {len(embeddings)} embeddings")
print("Next: python demo_similarity.py")