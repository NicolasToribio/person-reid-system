"""
Person Re-Identification System - Input and Preprocessing Module
Handles video stream input, frame extraction, and preprocessing
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Generator
import time

class VideoStreamProcessor:
    """Handles video input from camera or file and frame extraction"""
    
    def __init__(
        self,
        source: int | str = 0,
        target_size: Tuple[int, int] = (128, 256),  # width x height
        frame_interval: int = 30,  # Extract every Nth frame
        max_fps: int = 30
    ):
        """
        Initialize video stream processor
        
        Args:
            source: Camera index (0 for default) or video file path
            target_size: Target dimensions (width, height) for resizing
            frame_interval: Extract every N frames (reduces processing load)
            max_fps: Maximum frames per second to process
        """
        self.source = source
        self.target_size = target_size
        self.frame_interval = frame_interval
        self.max_fps = max_fps
        self.min_frame_time = 1.0 / max_fps
        
        self.cap = None
        self.frame_count = 0
        self.is_running = False
        
    def start(self) -> bool:
        """Start video capture"""
        self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            print(f"Error: Could not open video source {self.source}")
            return False
            
        self.is_running = True
        print(f"Video stream started from source: {self.source}")
        
        # Get video properties
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Stream properties - FPS: {fps}, Resolution: {width}x{height}")
        
        return True
    
    def get_frames(self) -> Generator[Tuple[np.ndarray, int], None, None]:
        """
        Generator that yields frames at specified intervals
        
        Yields:
            Tuple of (frame, frame_number)
        """
        if not self.is_running:
            print("Stream not started. Call start() first.")
            return
            
        last_time = time.time()
        
        while self.is_running:
            ret, frame = self.cap.read()
            
            if not ret:
                print("End of video stream or read error")
                break
            
            # Control frame rate
            current_time = time.time()
            elapsed = current_time - last_time
            
            if elapsed < self.min_frame_time:
                time.sleep(self.min_frame_time - elapsed)
                last_time = time.time()
            else:
                last_time = current_time
            
            self.frame_count += 1
            
            # Only yield frames at specified intervals
            if self.frame_count % self.frame_interval == 0:
                yield frame, self.frame_count
    
    def stop(self):
        """Stop video capture and release resources"""
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
        print("Video stream stopped")


class FramePreprocessor:
    """Preprocesses frames for Re-ID model input"""
    
    def __init__(
        self,
        target_size: Tuple[int, int] = (128, 256),
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    ):
        """
        Initialize preprocessor
        
        Args:
            target_size: Target dimensions (width, height)
            mean: ImageNet mean for normalization (RGB)
            std: ImageNet std for normalization (RGB)
        """
        self.target_size = target_size
        self.mean = np.array(mean).reshape(1, 1, 3)
        self.std = np.array(std).reshape(1, 1, 3)
    
    def resize(self, frame: np.ndarray) -> np.ndarray:
        """Resize frame to target size"""
        return cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)
    
    def normalize(self, frame: np.ndarray) -> np.ndarray:
        """
        Normalize frame using ImageNet statistics
        
        Args:
            frame: RGB image in range [0, 255]
            
        Returns:
            Normalized image in range [-1, 1] approximately
        """
        # Convert to float and scale to [0, 1]
        frame = frame.astype(np.float32) / 255.0
        
        # Normalize using ImageNet mean and std
        frame = (frame - self.mean) / self.std
        
        return frame
    
    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Full preprocessing pipeline
        
        Args:
            frame: Raw BGR frame from OpenCV
            
        Returns:
            Preprocessed RGB frame ready for model input
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize
        frame_resized = self.resize(frame_rgb)
        
        # Normalize
        frame_normalized = self.normalize(frame_resized)
        
        return frame_normalized
    
    def preprocess_batch(self, frames: list) -> np.ndarray:
        """
        Preprocess multiple frames into a batch
        
        Args:
            frames: List of raw BGR frames
            
        Returns:
            Batch array of shape (N, H, W, C)
        """
        processed = [self.preprocess(frame) for frame in frames]
        return np.stack(processed, axis=0)


class PersonDetector:
    """Simple person detection using OpenCV's DNN module"""
    
    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize person detector
        
        Args:
            confidence_threshold: Minimum confidence for detection
        """
        self.confidence_threshold = confidence_threshold
        self.net = None
        self.load_model()
    
    def load_model(self):
        """Load pre-trained person detection model"""
        # Using MobileNet-SSD (lightweight for real-time processing)
        # You'll need to download these files - see setup instructions
        try:
            model_path = "models/detection/MobileNetSSD_deploy.caffemodel"
            config_path = "models/detection/MobileNetSSD_deploy.prototxt"
            
            self.net = cv2.dnn.readNetFromCaffe(config_path, model_path)
            print("Person detection model loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load detection model: {e}")
            print("Person detection will be skipped. See setup instructions.")
    
    def detect_persons(self, frame: np.ndarray) -> list:
        """
        Detect persons in frame
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of bounding boxes [(x1, y1, x2, y2), ...]
        """
        if self.net is None:
            # Return full frame as single detection if model not loaded
            h, w = frame.shape[:2]
            return [(0, 0, w, h)]
        
        h, w = frame.shape[:2]
        
        # Prepare blob for detection
        blob = cv2.dnn.blobFromImage(
            frame, 0.007843, (300, 300), (127.5, 127.5, 127.5), False
        )
        
        self.net.setInput(blob)
        detections = self.net.forward()
        
        persons = []
        
        # Process detections
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            class_id = int(detections[0, 0, i, 1])
            
            # Class 15 is 'person' in COCO dataset
            if class_id == 15 and confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                
                # Ensure box is within frame bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                persons.append((x1, y1, x2, y2))
        
        return persons
    
    def crop_persons(self, frame: np.ndarray, boxes: list) -> list:
        """
        Crop person regions from frame
        
        Args:
            frame: Input frame
            boxes: List of bounding boxes
            
        Returns:
            List of cropped person images
        """
        crops = []
        for x1, y1, x2, y2 in boxes:
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:  # Ensure crop is valid
                crops.append(crop)
        return crops


# Example usage and testing
if __name__ == "__main__":
    # Initialize components
    stream = VideoStreamProcessor(
        source=0,  # Use default camera
        target_size=(128, 256),
        frame_interval=10,  # Process every 10th frame
        max_fps=30
    )
    
    preprocessor = FramePreprocessor(target_size=(128, 256))
    detector = PersonDetector(confidence_threshold=0.5)
    
    # Create output directory for samples
    output_dir = Path("output/preprocessed_samples")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Starting video stream processing...")
    print("Press 'q' to quit")
    
    if stream.start():
        sample_count = 0
        
        for frame, frame_num in stream.get_frames():
            # Detect persons
            person_boxes = detector.detect_persons(frame)
            person_crops = detector.crop_persons(frame, person_boxes)
            
            print(f"Frame {frame_num}: Detected {len(person_crops)} person(s)")
            
            # Preprocess crops
            if person_crops:
                preprocessed = preprocessor.preprocess_batch(person_crops)
                
                # Save a few samples for verification
                if sample_count < 5:
                    for i, crop in enumerate(person_crops):
                        crop_path = output_dir / f"frame{frame_num}_person{i}.jpg"
                        cv2.imwrite(str(crop_path), crop)
                    sample_count += 1
            
            # Display frame with detections
            display_frame = frame.copy()
            for x1, y1, x2, y2 in person_boxes:
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            cv2.imshow("Person Detection", display_frame)
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        stream.stop()
        cv2.destroyAllWindows()
        print(f"\nSaved {sample_count} sample crops to {output_dir}")