"""
FS_live_demo.py
Live Re-ID demonstration with camera
Shows detection, tracking, and re-identification in real-time
"""

import cv2
import time
import random
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.FS_reid_pipeline import ReIDPipeline

def main():
    print("="*60)
    print("LIVE PERSON RE-ID DEMO")
    print("="*60)
    
    # Initialize pipeline
    print("\nInitializing pipeline...")
    pipeline = ReIDPipeline(use_trained_model=True)
    
    # Try to load existing gallery
    pipeline.load_gallery()
    
    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("✗ Cannot open camera")
        print("  Try changing camera index or use video file")
        return
    
    print("✓ Camera opened")
    print("\n" + "="*60)
    print("CONTROLS")
    print("="*60)
    print("  C - Clear gallery (reset all IDs)")
    print("  S - Save gallery to disk")
    print("  Q - Quit")
    print("="*60)
    print("\nStarting live demo...\n")
    
    # Stats
    frame_count = 0
    start_time = time.time()
    
    # Color map for person IDs
    colors = {}
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame")
                break
            
            frame_count += 1
            
            # Skip frames for stability
            if frame_count % 3 != 0:  # Only process every 3rd frame
                results = pipeline.process_frame(frame) # Process frame through pipeline

            # Draw results
            for box, track_id, person_id, similarity in results:
                x1, y1, x2, y2 = box
                
                # Assign consistent color to each ID
                if person_id not in colors:
                    colors[person_id] = (
                        random.randint(50, 255),
                        random.randint(50, 255),
                        random.randint(50, 255)
                    )
                
                color = colors[person_id]
                
                # Draw bounding box
                thickness = 3 if similarity > 0.9 else 2
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                
                # Draw label background
                label = f"{person_id if person_id else f'Track_{track_id}'}"
                if similarity < 1.0:
                    label += f" ({similarity:.2f})"
                
                (label_w, label_h), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )
                cv2.rectangle(frame, (x1, y1 - label_h - 10), 
                            (x1 + label_w + 10, y1), color, -1)
                
                # Draw label text
                cv2.putText(frame, label, (x1 + 5, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Draw info panel
            fps = frame_count / (time.time() - start_time) if frame_count > 0 else 0
            
            # Semi-transparent overlay
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (350, 120), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
            
            # Stats text
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Gallery: {len(set(pipeline.gallery_ids))} persons", (20, 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"In frame: {len(results)}", (20, 95),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow("Person Re-ID - Live Demo [C=Clear, S=Save, Q=Quit]", frame)
            
            # Handle keyboard
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == ord('Q'):
                print("\nQuitting...")
                break
            
            elif key == ord('c') or key == ord('C'):
                pipeline.clear_gallery()
                colors.clear()
            
            elif key == ord('s') or key == ord('S'):
                pipeline.save_gallery()
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Auto-save on exit
        if len(pipeline.gallery_embeddings) > 0:
            pipeline.save_gallery()
        
        # Final stats
        elapsed = time.time() - start_time
        print("\n" + "="*60)
        print("SESSION SUMMARY")
        print("="*60)
        print(f"Duration: {elapsed:.1f}s")
        print(f"Frames processed: {frame_count}")
        print(f"Average FPS: {frame_count/elapsed:.1f}")
        print(f"Unique persons: {len(set(pipeline.gallery_ids))}")
        print(f"Total samples: {len(pipeline.gallery_embeddings)}")
        print("="*60)

if __name__ == "__main__":
    main()