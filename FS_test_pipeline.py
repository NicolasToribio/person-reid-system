"""
FS_test_pipeline.py
Test integrated pipeline on static images
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.FS_reid_pipeline import ReIDPipeline
import cv2

def main():
    print("="*60)
    print("TESTING RE-ID PIPELINE ON STATIC IMAGES")
    print("="*60)
    
    # Initialize pipeline
    pipeline = ReIDPipeline(use_trained_model=True)  # Use pretrained for now
    pipeline.tracker = None #added to correct for changes to reid pipeline

    # Find test images
    img_dir = Path("results/images")
    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    
    if len(images) == 0:
        print(f"\n✗ No images found in {img_dir}/")
        print("Add some test images (e.g., me_1.jpg, other_1.jpg) and rerun")
        return
    
    print(f"\n✓ Found {len(images)} test images")
    print("\nProcessing...\n")
    
    # Process each image
    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"✗ Could not load {img_path.name}")
            continue
        
        results = pipeline.process_frame(frame)

        print(f"{img_path.name}:")
        for box, track_id, person_id, similarity in results:
            print(f"  → {person_id}: similarity {similarity:.3f}")
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Images processed: {len(images)}")
    print(f"Unique persons detected: {len(set(pipeline.gallery_ids))}")
    print(f"Total embeddings: {len(pipeline.gallery_embeddings)}")
    
    # Save gallery
    pipeline.save_gallery("data/test_gallery.npz")
    
    print("\n✓ Test complete!")

if __name__ == "__main__":
    main()