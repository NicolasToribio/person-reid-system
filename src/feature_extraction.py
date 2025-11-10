"""
Person Re-Identification System - Feature Extraction Module
CNN-based feature extraction using ResNet-50
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
import numpy as np
from pathlib import Path
from typing import Union, List

class ReIDFeatureExtractor(nn.Module):
    """
    ResNet-50 based feature extractor for Person Re-Identification
    Outputs 128-dimensional embedding vectors
    """
    
    def __init__(
        self,
        embedding_dim: int = 128,
        pretrained: bool = True,
        dropout_rate: float = 0.5
    ):
        """
        Initialize feature extractor
        
        Args:
            embedding_dim: Dimension of output embedding (default: 128)
            pretrained: Use ImageNet pretrained weights
            dropout_rate: Dropout probability for regularization
        """
        super(ReIDFeatureExtractor, self).__init__()
        
        self.embedding_dim = embedding_dim
        
        # Load ResNet-50 backbone
        resnet50 = models.resnet50(pretrained=pretrained)
        
        # Remove the final fully connected layer
        # ResNet-50 outputs 2048-dimensional features before FC
        self.backbone = nn.Sequential(*list(resnet50.children())[:-1])
        
        # Add custom layers for Re-ID
        self.feature_dim = 2048  # ResNet-50 output dimension
        
        # Bottleneck layer to reduce to embedding_dim
        self.bottleneck = nn.Sequential(
            nn.Linear(self.feature_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate)
        )
        
        # L2 normalization for embedding
        self.l2_norm = nn.functional.normalize
        
        print(f"ReID Feature Extractor initialized:")
        print(f"  - Backbone: ResNet-50 (pretrained={pretrained})")
        print(f"  - Embedding dimension: {embedding_dim}")
        print(f"  - Dropout rate: {dropout_rate}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            L2-normalized embeddings of shape (B, embedding_dim)
        """
        # Extract features using ResNet-50 backbone
        features = self.backbone(x)
        
        # Flatten: (B, 2048, 1, 1) -> (B, 2048)
        features = features.view(features.size(0), -1)
        
        # Pass through bottleneck
        embeddings = self.bottleneck(features)
        
        # L2 normalize embeddings
        embeddings = self.l2_norm(embeddings, p=2, dim=1)
        
        return embeddings
    
    def extract_features(
        self,
        images: Union[np.ndarray, torch.Tensor],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Extract features from images in batches
        
        Args:
            images: NumPy array or tensor of preprocessed images
            batch_size: Batch size for processing
            
        Returns:
            NumPy array of embeddings (N, embedding_dim)
        """
        self.eval()
        device = next(self.parameters()).device
        
        # Convert to tensor if numpy array
        if isinstance(images, np.ndarray):
            # Assume images are (N, H, W, C) - convert to (N, C, H, W)
            images = torch.from_numpy(images).permute(0, 3, 1, 2).float()
        
        embeddings_list = []
        
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i + batch_size].to(device)
                embeddings = self.forward(batch)
                embeddings_list.append(embeddings.cpu())
        
        # Concatenate all batches
        all_embeddings = torch.cat(embeddings_list, dim=0)
        
        return all_embeddings.numpy()
    
    def save_model(self, path: Union[str, Path]):
        """Save model weights"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'state_dict': self.state_dict(),
            'embedding_dim': self.embedding_dim,
            'feature_dim': self.feature_dim
        }, path)
        
        print(f"Model saved to {path}")
    
    def load_model(self, path: Union[str, Path]):
        """Load model weights"""
        checkpoint = torch.load(path, map_location='cpu')
        self.load_state_dict(checkpoint['state_dict'])
        print(f"Model loaded from {path}")


class FeatureExtractorPipeline:
    """
    Complete pipeline for feature extraction
    Handles model loading, device management, and batch processing
    """
    
    def __init__(
        self,
        model_path: str = None,
        embedding_dim: int = 128,
        device: str = 'auto'
    ):
        """
        Initialize feature extraction pipeline
        
        Args:
            model_path: Path to saved model (None for pretrained only)
            embedding_dim: Embedding dimension
            device: Device to use ('auto', 'cuda', or 'cpu')
        """
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Initialize model
        self.model = ReIDFeatureExtractor(
            embedding_dim=embedding_dim,
            pretrained=True
        )
        
        # Load fine-tuned weights if provided
        if model_path and Path(model_path).exists():
            self.model.load_model(model_path)
        
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def extract(
        self,
        images: np.ndarray,
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Extract features from preprocessed images
        
        Args:
            images: Preprocessed images (N, H, W, C) normalized
            batch_size: Batch size for processing
            
        Returns:
            Feature embeddings (N, embedding_dim)
        """
        return self.model.extract_features(images, batch_size=batch_size)
    
    def extract_single(self, image: np.ndarray) -> np.ndarray:
        """
        Extract features from a single image
        
        Args:
            image: Single preprocessed image (H, W, C)
            
        Returns:
            Feature embedding (embedding_dim,)
        """
        # Add batch dimension
        image_batch = np.expand_dims(image, axis=0)
        embedding = self.extract(image_batch, batch_size=1)
        return embedding[0]


class EmbeddingDatabase:
    """
    Simple database for storing and retrieving embeddings
    """
    
    def __init__(self, save_path: str = "data/embeddings/gallery.npz"):
        """
        Initialize embedding database
        
        Args:
            save_path: Path to save/load database
        """
        self.save_path = Path(save_path)
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        
        self.embeddings = []
        self.ids = []
        self.metadata = []
        
        # Try to load existing database
        if self.save_path.exists():
            self.load()
    
    def add(
        self,
        embedding: np.ndarray,
        person_id: str,
        metadata: dict = None
    ):
        """
        Add embedding to database
        
        Args:
            embedding: Feature embedding vector
            person_id: Unique identifier for person
            metadata: Optional metadata (timestamp, location, etc.)
        """
        self.embeddings.append(embedding)
        self.ids.append(person_id)
        self.metadata.append(metadata or {})
    
    def get_all_embeddings(self) -> np.ndarray:
        """Get all embeddings as array"""
        if not self.embeddings:
            return np.array([])
        return np.stack(self.embeddings, axis=0)
    
    def get_all_ids(self) -> list:
        """Get all IDs"""
        return self.ids
    
    def save(self):
        """Save database to disk"""
        if not self.embeddings:
            print("No embeddings to save")
            return
        
        np.savez(
            self.save_path,
            embeddings=np.stack(self.embeddings, axis=0),
            ids=np.array(self.ids),
            metadata=np.array(self.metadata)
        )
        print(f"Database saved to {self.save_path} ({len(self.embeddings)} embeddings)")
    
    def load(self):
        """Load database from disk"""
        data = np.load(self.save_path, allow_pickle=True)
        
        self.embeddings = list(data['embeddings'])
        self.ids = list(data['ids'])
        self.metadata = list(data['metadata'])
        
        print(f"Database loaded from {self.save_path} ({len(self.embeddings)} embeddings)")
    
    def clear(self):
        """Clear all data"""
        self.embeddings = []
        self.ids = []
        self.metadata = []
        print("Database cleared")
    
    def __len__(self):
        return len(self.embeddings)


# Example usage
if __name__ == "__main__":
    print("Testing Feature Extraction Pipeline")
    print("=" * 50)
    
    # Initialize pipeline
    pipeline = FeatureExtractorPipeline(
        embedding_dim=128,
        device='auto'
    )
    
    # Create dummy preprocessed images (simulating real data)
    # Shape: (batch_size, height, width, channels)
    dummy_images = np.random.randn(5, 256, 128, 3).astype(np.float32)
    
    print(f"\nExtracting features from {len(dummy_images)} images...")
    embeddings = pipeline.extract(dummy_images, batch_size=2)
    
    print(f"Output shape: {embeddings.shape}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"L2 norms: {np.linalg.norm(embeddings, axis=1)}")
    
    # Test database
    print("\n" + "=" * 50)
    print("Testing Embedding Database")
    
    db = EmbeddingDatabase()
    
    # Add embeddings
    for i, emb in enumerate(embeddings):
        db.add(
            embedding=emb,
            person_id=f"person_{i}",
            metadata={'frame': i * 10, 'timestamp': f"2025-10-24 12:00:{i:02d}"}
        )
    
    print(f"Database size: {len(db)}")
    
    # Save and reload
    db.save()
    
    db_new = EmbeddingDatabase()
    print(f"Reloaded database size: {len(db_new)}")
    print(f"IDs in database: {db_new.get_all_ids()}")
    
    print("\nFeature extraction module ready!")