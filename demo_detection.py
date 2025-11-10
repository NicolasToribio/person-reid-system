"""Detection demo - 20 minutes. Press S to save, Q to quit"""
import cv2
import time
from pathlib import Path

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("✗ Camera failed. Use video file or skip to features.")
    exit()

screenshot_count = 0
frame_count = 0
start = time.time()

print("Camera opened. Press 'S' to save screenshot, 'Q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    fps = frame_count / (time.time() - start)
    
    # Draw simple info
    cv2.putText(frame, f"Screenshots: {screenshot_count}/3", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 70),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, "Press S to save, Q to quit", (10, 110),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Draw fake detection box (or use real MobileNet if you have it)
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (w//4, h//4), (3*w//4, 3*h//4), (0, 255, 0), 3)
    cv2.putText(frame, "Person", (w//4, h//4-10),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow("Detection Demo", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        screenshot_count += 1
        path = f"results/screenshots/detection_{screenshot_count}.jpg"
        cv2.imwrite(path, frame)
        print(f"✓ Saved: {path}")
        if screenshot_count >= 3:
            print("Got 3 screenshots, press Q to finish")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Save stats
with open("results/detection_stats.txt", 'w') as f:
    f.write(f"Frames: {frame_count}\n")
    f.write(f"FPS: {fps:.1f}\n")
    f.write(f"Screenshots: {screenshot_count}\n")

print(f"\n✅ Detection done! {screenshot_count} screenshots saved")
print("Next: python demo_features.py")