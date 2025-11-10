"""
Person Re-Identification System - Utilities Module
Helper functions for visualization, logging, and data management
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Optional
import json

class Logger:
    """Simple logging utility for tracking system events"""
    
    def __init__(self, log_dir: str = "output/logs", log_name: str = None):
        """
        Initialize logger
        
        Args:
            log_dir: Directory to store logs
            log_name: Name of log file (auto-generated if None)
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        if log_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_name = f"reid_log_{timestamp}.txt"
        
        self.log_path = self.log_dir / log_name
        self.start_time = datetime.now()
        
        # Write header
        self._write(f"{'=' * 60}")
        self._write(f"Person Re-ID System Log")
        self._write(f"Started: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        self._write(f"{'=' * 60}\n")
    
    def _write(self, message: str):
        """Write message to log file"""
        with open(self.log_path, 'a') as f:
            f.write(message + '\n')
    
    def log(self, message: str, level: str = "INFO"):
        """
        Log a message with timestamp
        
        Args:
            message: Message to log
            level: Log level (INFO, WARNING, ERROR)
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] [{level}] {message}"
        self._write(log_entry)
        print(log_entry)
    
    def info(self, message: str):
        self.log(message, "INFO")
    
    def warning(self, message: str):
        self.log(message, "WARNING")
    
    def error(self, message: str):
        self.log(message, "ERROR")
    
    def log_stats(self, stats: dict):
        """Log statistics dictionary"""
        self._write("\n" + "=" * 40)
        self._write("Statistics:")
        for key, value in stats.items():
            self._write(f"  {key}: {value}")
        self._write("=" * 40 + "\n")


class Visualizer:
    """Visualization utilities for person detection and Re-ID"""
    
    @staticmethod
    def draw_detections(
        frame: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
        labels: Optional[List[str]] = None,
        confidences: Optional[List[float]] = None,
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> np.ndarray:
        """
        Draw bounding boxes on frame
        
        Args:
            frame: Input frame (BGR)
            boxes: List of (x1, y1, x2, y2) boxes
            labels: Optional labels for each box
            confidences: Optional confidence scores
            color: Box color (BGR)
            
        Returns:
            Frame with drawn boxes
        """
        output = frame.copy()
        
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            # Draw box
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label text
            text_parts = []
            if labels and i < len(labels):
                text_parts.append(labels[i])
            if confidences and i < len(confidences):
                text_parts.append(f"{confidences[i]:.2f}")
            
            if text_parts:
                text = " | ".join(text_parts)
                
                # Add text background
                (text_w, text_h), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                )
                cv2.rectangle(
                    output, 
                    (x1, y1 - text_h - 10), 
                    (x1 + text_w + 10, y1),
                    color, 
                    -1
                )
                
                # Draw text
                cv2.putText(
                    output, text, (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
                )
        
        return output
    
    @staticmethod
    def create_person_grid(
        crops: List[np.ndarray],
        labels: Optional[List[str]] = None,
        grid_size: Tuple[int, int] = None
    ) -> np.ndarray:
        """
        Create a grid visualization of person crops
        
        Args:
            crops: List of person crop images
            labels: Optional labels for each crop
            grid_size: (rows, cols) for grid layout
            
        Returns:
            Grid image
        """
        if not crops:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        n_crops = len(crops)
        
        # Auto-calculate grid size if not provided
        if grid_size is None:
            cols = int(np.ceil(np.sqrt(n_crops)))
            rows = int(np.ceil(n_crops / cols))
        else:
            rows, cols = grid_size
        
        # Resize all crops to same size
        target_h, target_w = 256, 128
        resized_crops = [cv2.resize(crop, (target_w, target_h)) for crop in crops]
        
        # Create grid
        grid = np.zeros((rows * target_h, cols * target_w, 3), dtype=np.uint8)
        
        for idx, crop in enumerate(resized_crops):
            if idx >= rows * cols:
                break
            
            row = idx // cols
            col = idx % cols
            
            y1 = row * target_h
            y2 = y1 + target_h
            x1 = col * target_w
            x2 = x1 + target_w
            
            grid[y1:y2, x1:x2] = crop
            
            # Add label if provided
            if labels and idx < len(labels):
                cv2.putText(
                    grid, labels[idx], (x1 + 5, y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2
                )
        
        return grid
    
    @staticmethod
    def plot_embeddings_similarity(
        embeddings: np.ndarray,
        labels: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot similarity matrix of embeddings
        
        Args:
            embeddings: Array of embeddings (N, D)
            labels: Optional labels for each embedding
            save_path: Path to save figure
        """
        # Compute similarity matrix
        similarity = np.dot(embeddings, embeddings.T)
        
        # Create figure
        plt.figure(figsize=(10, 8))
        
        im = plt.imshow(similarity, cmap='viridis', vmin=-1, vmax=1)
        plt.colorbar(im, label='Cosine Similarity')
        
        plt.title('Embedding Similarity Matrix')
        plt.xlabel('Embedding Index')
        plt.ylabel('Embedding Index')
        
        # Add labels if provided
        if labels:
            plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
            plt.yticks(range(len(labels)), labels)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Similarity matrix saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


class PerformanceMonitor:
    """Monitor system performance metrics"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        self.frame_times = []
        self.detection_times = []
        self.feature_times = []
        self.total_frames = 0
        self.total_detections = 0
    
    def record_frame_time(self, time_ms: float):
        """Record time taken to process a frame"""
        self.frame_times.append(time_ms)
        self.total_frames += 1
    
    def record_detection_time(self, time_ms: float):
        """Record time taken for detection"""
        self.detection_times.append(time_ms)
    
    def record_feature_time(self, time_ms: float):
        """Record time taken for feature extraction"""
        self.feature_times.append(time_ms)
    
    def record_detections(self, n_detections: int):
        """Record number of detections"""
        self.total_detections += n_detections
    
    def get_stats(self) -> dict:
        """Get performance statistics"""
        stats = {
            'total_frames': self.total_frames,
            'total_detections': self.total_detections,
            'avg_detections_per_frame': self.total_detections / max(self.total_frames, 1)
        }
        
        if self.frame_times:
            stats['avg_frame_time_ms'] = np.mean(self.frame_times)
            stats['avg_fps'] = 1000.0 / np.mean(self.frame_times)
        
        if self.detection_times:
            stats['avg_detection_time_ms'] = np.mean(self.detection_times)
        
        if self.feature_times:
            stats['avg_feature_time_ms'] = np.mean(self.feature_times)
        
        return stats
    
    def print_stats(self):
        """Print performance statistics"""
        stats = self.get_stats()
        
        print("\n" + "=" * 50)
        print("Performance Statistics:")
        print("=" * 50)
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"{key}: {value:.2f}")
            else:
                print(f"{key}: {value}")
        print("=" * 50 + "\n")


class ConfigManager:
    """Configuration management utility"""
    
    @staticmethod
    def create_default_config(save_path: str = "config/config.yaml"):
        """Create default configuration file"""
        import yaml
        
        config = {
            'video': {
                'source': 0,
                'frame_interval': 10,
                'max_fps': 30,
                'target_width': 128,
                'target_height': 256
            },
            'detection': {
                'confidence_threshold': 0.5,
                'model_type': 'mobilenet-ssd'
            },
            'features': {
                'embedding_dim': 128,
                'batch_size': 32,
                'device': 'auto',
                'model_path': None
            },
            'preprocessing': {
                'imagenet_mean': [0.485, 0.456, 0.406],
                'imagenet_std': [0.229, 0.224, 0.225]
            },
            'database': {
                'save_path': 'data/embeddings/gallery.npz',
                'auto_save': True,
                'save_interval': 50
            },
            'output': {
                'save_samples': True,
                'sample_dir': 'output/preprocessed_samples',
                'log_dir': 'output/logs',
                'max_samples': 100
            }
        }
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        
        print(f"Default configuration saved to {save_path}")
        return config
    
    @staticmethod
    def validate_config(config: dict) -> bool:
        """Validate configuration dictionary"""
        required_keys = ['video', 'detection', 'features', 'preprocessing', 'database', 'output']
        
        for key in required_keys:
            if key not in config:
                print(f"Error: Missing required config section: {key}")
                return False
        
        # Validate video source
        if not isinstance(config['video']['source'], (int, str)):
            print("Error: video.source must be int or str")
            return False
        
        # Validate dimensions
        if config['video']['target_width'] <= 0 or config['video']['target_height'] <= 0:
            print("Error: Invalid target dimensions")
            return False
        
        return True


# Utility functions
def calculate_iou(box1: Tuple[int, int, int, int], 
                  box2: Tuple[int, int, int, int]) -> float:
    """
    Calculate Intersection over Union of two boxes
    
    Args:
        box1, box2: (x1, y1, x2, y2) format
        
    Returns:
        IoU score
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate areas
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    # Calculate union
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


# Example usage
if __name__ == "__main__":
    # Test logger
    logger = Logger()
    logger.info("System initialized")
    logger.warning("Low confidence detection")
    logger.error("Failed to load model")
    logger.log_stats({
        'frames_processed': 100,
        'detections': 45,
        'avg_fps': 28.5
    })
    
    # Test performance monitor
    monitor = PerformanceMonitor()
    for i in range(100):
        monitor.record_frame_time(33.3)  # ~30 FPS
        monitor.record_detections(2)
    
    monitor.print_stats()
    
    # Create default config
    ConfigManager.create_default_config()
    
    print("\nUtilities module ready!")