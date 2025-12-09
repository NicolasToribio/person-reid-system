"""
FS_tracking.py
Stage 6: Temporal Tracking for Person Re-ID
Maintains persistent IDs across frames
"""

import numpy as np
from collections import deque

class Track:
    """Single person track"""
    
    def __init__(self, track_id, embedding, box):
        self.track_id = track_id
        self.embeddings = deque(maxlen=30)  # Keep last 10 embeddings
        self.embeddings.append(embedding)
        self.box = box
        self.age = 0
        self.hits = 1
        self.time_since_update = 0
        self.person_id = None  # Matched person ID from gallery
        
    def update(self, embedding, box):
        """Update track with new detection"""
        self.embeddings.append(embedding)
        self.box = box
        self.hits += 1
        self.time_since_update = 0
        self.age += 1
        
    def mark_missed(self):
        """Mark that track wasn't matched this frame"""
        self.time_since_update += 1
        self.age += 1
    
    def get_average_embedding(self):
        """Get average of recent embeddings"""
        return np.mean(list(self.embeddings), axis=0)
    
    def is_confirmed(self):
        """Track confirmed if seen in multiple frames"""
        return self.hits >= 2
    
    def is_deleted(self):
        """Track should be deleted if not seen recently"""
        return self.time_since_update > 60


class PersonTracker:
    """
    Temporal tracking for person Re-ID
    Maintains persistent IDs across frames
    """
    
    def __init__(self, max_age=60, iou_threshold=0.2, similarity_threshold=0.70):
        """
        Args:
            max_age: Max frames to keep track without detection
            iou_threshold: Min IoU for box matching
            similarity_threshold: Min similarity for embedding matching
        """
        self.max_age = max_age
        self.iou_threshold = iou_threshold
        self.similarity_threshold = similarity_threshold
        
        self.tracks = []
        self.next_track_id = 1
        
    def compute_iou(self, box1, box2):
        """Compute IoU between two boxes"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def match_detections_to_tracks(self, boxes, embeddings):
        """
        Match current detections to existing tracks
        Returns: (matched_tracks, unmatched_detections)
        """
        if len(self.tracks) == 0:
            return [], list(range(len(boxes)))
        
        # Compute cost matrix (1 - similarity)
        cost_matrix = np.zeros((len(self.tracks), len(boxes)))
        
        for t_idx, track in enumerate(self.tracks):
            track_emb = track.get_average_embedding()
            
            for d_idx in range(len(boxes)):
                # Embedding similarity
                emb_sim = np.dot(track_emb, embeddings[d_idx])
                
                # Box IoU
                iou = self.compute_iou(track.box, boxes[d_idx])
                
                # Combined cost (lower is better)
                # Weight embedding similarity higher
                cost = (1 - emb_sim) * 0.7 + (1 - iou) * 0.3
                cost_matrix[t_idx, d_idx] = cost
        
        # Simple greedy matching
        matched = []
        unmatched_detections = list(range(len(boxes)))
        
        for t_idx in range(len(self.tracks)):
            if len(unmatched_detections) == 0:
                break
            
            # Find best match for this track
            best_det_idx = None
            best_cost = float('inf')
            
            for d_idx in unmatched_detections:
                if cost_matrix[t_idx, d_idx] < best_cost:
                    best_cost = cost_matrix[t_idx, d_idx]
                    best_det_idx = d_idx
            
            # Accept match if cost is low enough
            if best_cost < 0.5: #previously (1 - self.similarity_threshold):
                matched.append((t_idx, best_det_idx))
                unmatched_detections.remove(best_det_idx)
        
        return matched, unmatched_detections
    
    def update(self, boxes, embeddings, gallery_embeddings=None, gallery_ids=None):
        """
        Update tracker with new detections
        
        Args:
            boxes: List of bounding boxes [(x1,y1,x2,y2), ...]
            embeddings: List of embeddings for each box
            gallery_embeddings: Optional gallery for Re-ID matching
            gallery_ids: Optional gallery IDs
            
        Returns:
            List of (box, track_id, person_id, similarity)
        """
        # Match detections to tracks
        matched, unmatched_detections = self.match_detections_to_tracks(boxes, embeddings)
        
        # Update matched tracks
        for track_idx, det_idx in matched:
            self.tracks[track_idx].update(embeddings[det_idx], boxes[det_idx])
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            new_track = Track(
                track_id=self.next_track_id,
                embedding=embeddings[det_idx],
                box=boxes[det_idx]
            )
            self.tracks.append(new_track)
            self.next_track_id += 1
        
        # Mark missed tracks
        for t_idx in range(len(self.tracks)):
            if not any(t_idx == m[0] for m in matched):
                self.tracks[t_idx].mark_missed()
        
        # Match tracks to gallery (Re-ID)
        if gallery_embeddings is not None and gallery_ids is not None:
            for track in self.tracks:
                if len(gallery_embeddings) > 0:
                    track_emb = track.get_average_embedding()
                    similarities = [np.dot(track_emb, gal) for gal in gallery_embeddings]
                    best_idx = np.argmax(similarities)
                    best_sim = similarities[best_idx]
                    
                    if best_sim >= 0.83:  # Use trained model threshold
                        track.person_id = gallery_ids[best_idx]
        
        # Remove old tracks
        matched_track_indices = [m[0] for m in matched]
        for i in range(len(self.tracks)-1, -1, -1):  # Iterate backwards
            if i not in matched_track_indices:
                self.tracks[i].mark_missed()
                if self.tracks[i].time_since_update > 15:  # Delete after 15 missed frames
                    del self.tracks[i]
        #self.tracks = [t for t in self.tracks if not t.is_deleted()]
        
        # Prepare output
        results = []
        for track in self.tracks:
            if track.is_confirmed():  # Only return confirmed tracks
                similarity = 1.0 if track.person_id else 0.0
                results.append((
                    track.box,
                    track.track_id,
                    track.person_id,
                    similarity
                ))
        
        return results
    
    def get_active_tracks(self):
        """Get currently active tracks"""
        return [t for t in self.tracks if t.time_since_update == 0]
    
    def reset(self):
        """Reset tracker"""
        self.tracks = []
        self.next_track_id = 1


# Test
if __name__ == "__main__":
    print("Testing PersonTracker...")
    
    tracker = PersonTracker()
    
    # Simulate 3 frames
    for frame_idx in range(3):
        print(f"\nFrame {frame_idx + 1}")
        
        # Simulate detections
        boxes = [
            (100, 100, 200, 300),
            (300, 150, 400, 350)
        ]
        embeddings = [
            np.random.randn(512),
            np.random.randn(512)
        ]
        
        # Normalize
        embeddings = [e / np.linalg.norm(e) for e in embeddings]
        
        results = tracker.update(boxes, embeddings)
        
        print(f"Active tracks: {len(results)}")
        for box, track_id, person_id, sim in results:
            print(f"  Track {track_id}: {person_id if person_id else 'New'}")
    
    print("\n✓ Tracker test complete")