"""
FS_reid_pipeline.py
Integrated Person Re-ID Pipeline - Stages 1-5
Combines detection, feature extraction, and matching
"""

import cv2
import torch
import torchreid
import numpy as np
from pathlib import Path
from torchvision import transforms
from src.FS_tracking import PersonTracker

class ReIDPipeline:
    """Complete Re-ID pipeline integrating all stages"""
    
    def __init__(self, use_trained_model=True):

        self.tracker = PersonTracker(max_age=30, iou_threshold=0.3)
        
        # Device setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Initializing Re-ID Pipeline on {self.device}")
        
        # Stage 2: Load detection model (MobileNet-SSD)
        print("Loading detection model...")
        try:
            self.detection_net = cv2.dnn.readNetFromCaffe(
                'models/detection/MobileNetSSD_deploy.prototxt',
                'models/detection/MobileNetSSD_deploy.caffemodel'
            )
            print("✓ Detection model loaded")
        except:
            print("⚠ Detection model not found - detection will be limited")
            self.detection_net = None
        
        # Stage 3: Load Re-ID model (OSNet)
        print("Loading Re-ID model...")
        self.reid_model = torchreid.models.build_model(
            name='osnet_x1_0',
            num_classes=751,
            pretrained=False  # Don't load pretrained
        )
        
        # Load trained weights if available
        if use_trained_model:
            model_path = 'models/reid/trained/model.pth.tar-60'
            if Path(model_path).exists():
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                self.reid_model.load_state_dict(checkpoint['state_dict'])
                print(f"✓ Loaded trained model from {model_path}")
            else:
                print(f"⚠ Trained model not found at {model_path}, using pretrained")
        
        self.reid_model.eval().to(self.device)
        
        # Transform for Re-ID
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Stage 4-5: Gallery database for matching
        self.gallery_embeddings = []
        self.gallery_ids = []
        self.next_id = 1
        
        print("✓ Pipeline initialized")
    
    def detect_persons(self, frame):
        """
        Stage 2: Person Detection
        Returns bounding boxes of detected persons
        """
        if self.detection_net is None:
            # Fallback: return full frame as one detection
            h, w = frame.shape[:2]
            return [(0, 0, w, h)]
        
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 0.007843, (300, 300), (127.5, 127.5, 127.5))
        self.detection_net.setInput(blob)
        detections = self.detection_net.forward()
        
        boxes = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            class_id = int(detections[0, 0, i, 1])
            
            # Class 15 is 'person' in COCO
            if class_id == 15 and confidence > 0.7:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                
                # Ensure valid box
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2))
        
        return boxes
    
    def extract_embedding(self, frame):
        """
        Stage 3/4: Embedding and Feature Extraction
        Extract Re-ID embedding from person image
        """
        tensor = self.transform(frame).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            embedding = self.reid_model(tensor).squeeze().cpu().numpy()
            # L2 normalize
            embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
    
    def match_person(self, embedding, threshold=0.75):  # Lower threshold
        """
        Stage 5: Similarity Matching
        Match embedding against gallery, return ID and similarity
        """
        if len(self.gallery_embeddings) == 0:
            return None, 0.0
        
        # Group embeddings by person ID and use max similarity
        from collections import defaultdict
        id_similarities = defaultdict(list)
        
        for i, gal in enumerate(self.gallery_embeddings):
            sim = np.dot(embedding, gal)
            id_similarities[self.gallery_ids[i]].append(sim)
        
        # Take max similarity per person (best matching pose)
        best_id, best_sim = None, 0.0
        for pid, sims in id_similarities.items():
            max_sim = max(sims)
            if max_sim > best_sim:
                best_sim = max_sim
                best_id = pid
        
        if best_sim >= threshold:
            return best_id, best_sim
        return None, best_sim
    
    def add_to_gallery(self, embedding, person_id=None):
        """Add new person to gallery database"""
        if person_id is None:
            person_id = f"Person_{self.next_id}"
            self.next_id += 1
        
        self.gallery_embeddings.append(embedding)
        self.gallery_ids.append(person_id)
        return person_id
    
    def process_frame(self, frame):
        """
        Complete pipeline with tracking: Detection → Features → Tracking → Matching
        """
        results = []
        
        # Stage 2: Detect persons
        boxes = self.detect_persons(frame)
        
        if len(boxes) == 0:
            # No detections - just update tracker with empty
            if hasattr(self, 'tracker'):
                return self.tracker.update([], [], self.gallery_embeddings, self.gallery_ids)
            return []
        
        # Process each detection
        embeddings = []
        for box in boxes:
            x1, y1, x2, y2 = box
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            
            # Stage 3: Extract embedding
            embedding = self.extract_embedding(crop)
            embeddings.append(embedding)
        
        '''
        Stage 6: Temporal Tracking
        Maintain persistent IDs as people move
        '''
        if hasattr(self, 'tracker') and self.tracker is not None and len(embeddings) > 0:
            # Tracker handles matching to gallery
            tracked_results = self.tracker.update(
                boxes[:len(embeddings)],  # Only boxes with valid embeddings
                embeddings,
                self.gallery_embeddings,
                self.gallery_ids
            )
            
            # Match to gallery BEFORE adding new persons to fix re-entry issue
            updated_results = []
            for box, track_id, person_id, similarity in tracked_results:
                if person_id is None and len(self.gallery_embeddings) > 0:
                    # Try matching this detection directly to gallery
                    # Find which embedding corresponds to this box
                    idx = next((j for j, b in enumerate(boxes[:len(embeddings)]) if b == box), None)
                    if idx is not None:
                        matched_id, sim = self.match_person(embeddings[idx])
                        if matched_id:
                            person_id = matched_id
                            similarity = sim
                
                # Only add to gallery if truly unmatched after gallery check
                if person_id is None:
                    # New person - add to gallery
                    # Find which embedding this track uses
                    idx = next((j for j, b in enumerate(boxes[:len(embeddings)]) if b == box), None)
                    if idx is not None:
                        new_id = self.add_to_gallery(embeddings[idx])
                        person_id = new_id
                        similarity = 1.0
                
                updated_results.append((box, track_id, person_id, similarity))
            
            return updated_results
        
        # No tracker - use old method
        for i, (box, embedding) in enumerate(zip(boxes, embeddings)):
            person_id, similarity = self.match_person(embedding)
            
            if person_id is None:
                person_id = self.add_to_gallery(embedding)
                similarity = 1.0
            
            # Return in tracking format (box, track_id, person_id, similarity)
            results.append((box, i+1, person_id, similarity))
        
        return results
    
    def save_gallery(self, path="data/gallery.npz"):
        """Save gallery database"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        if len(self.gallery_embeddings) == 0:
            print("No embeddings to save")
            return
        
        np.savez(path,
                 embeddings=np.array(self.gallery_embeddings),
                 ids=np.array(self.gallery_ids))
        print(f"✓ Gallery saved: {len(self.gallery_embeddings)} persons → {path}")
    
    def load_gallery(self, path="data/gallery.npz"):
        """Load gallery database"""
        if not Path(path).exists():
            print(f"No gallery found at {path}")
            return False
        
        data = np.load(path, allow_pickle=True)
        self.gallery_embeddings = list(data['embeddings'])
        self.gallery_ids = list(data['ids'])
        
        # Update next_id
        if self.gallery_ids:
            nums = [int(id.split('_')[1]) for id in self.gallery_ids if '_' in id]
            if nums:
                self.next_id = max(nums) + 1
        
        print(f"✓ Gallery loaded: {len(self.gallery_embeddings)} persons from {path}")
        return True
    
    def clear_gallery(self):
        """Clear gallery database"""
        self.gallery_embeddings.clear()
        self.gallery_ids.clear()
        self.next_id = 1
        print("✓ Gallery cleared")
    
    def get_stats(self):
        """Get pipeline statistics"""
        return {
            'total_persons': len(set(self.gallery_ids)),
            'total_embeddings': len(self.gallery_embeddings),
            'device': str(self.device),
            'model': 'OSNet-x1.0'
        }


# Test the pipeline
if __name__ == "__main__":
    print("Testing Re-ID Pipeline\n")
    
    # Initialize
    pipeline = ReIDPipeline(use_trained_model=True)
    
    # Test with dummy frame
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    results = pipeline.process_frame(dummy_frame)
    
    print(f"\nProcessed frame: {len(results)} detections")
    
    # Test save/load
    pipeline.save_gallery("data/test_gallery.npz")
    pipeline2 = ReIDPipeline()
    pipeline2.load_gallery("data/test_gallery.npz")
    
    print("\n✓ Pipeline test complete")