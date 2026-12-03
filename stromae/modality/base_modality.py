"""
Base modality class defining the interface for input modalities
"""
from dataclasses import dataclass
from typing import Optional, Tuple, List, Any, Dict, Callable
import torch
import torch.nn as nn


@dataclass
class ModalityConfig:
    """Configuration for a modality"""
    name: str
    modality_type: str  # 'video', 'pose', 'audio', 'text', etc.
    input_shape: Optional[Tuple[int, ...]] = None  # (C, T, H, W) for video
    embed_dim: int = 768
    patch_size: int = 16
    num_patches: Optional[int] = None
    temporal_size: Optional[int] = None
    spatial_size: Optional[int] = None
    description: str = ""
    
    def __post_init__(self):
        """Validate configuration"""
        if self.embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {self.embed_dim}")


class BaseModality(nn.Module):
    """
    Base class for input modalities.
    
    A modality is any input to the model (video, poses, audio, etc.)
    Subclasses should implement the forward method to process raw inputs
    and produce embeddings.
    """
    
    def __init__(self, config: ModalityConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.embed_dim
        
    def forward(self, x: Any) -> Tuple[torch.Tensor, Optional[int]]:
        """
        Process input and return embeddings.
        
        Args:
            x: Input data (format depends on modality)
            
        Returns:
            Tuple of:
                - embeddings: (B, N, D) tensor where N is number of patches, D is embed_dim
                - num_patches: Number of patches (optional, for concatenation info)
        """
        raise NotImplementedError("Subclasses must implement forward()")
    
    def get_num_patches(self) -> Optional[int]:
        """Get the number of patches this modality produces"""
        if self.config.num_patches is not None:
            return self.config.num_patches
        return None


class VideoModality(BaseModality):
    """
    Video modality using patch embedding
    """
    def __init__(
        self,
        config: ModalityConfig,
        patch_embed: Optional[nn.Module] = None,
        patch_embed_fn: Optional[Callable] = None,
    ):
        super().__init__(config)
        
        # Use provided patch_embed if available
        if patch_embed is not None:
            self.patch_embed = patch_embed
        # Otherwise create one using the factory function
        elif patch_embed_fn is not None:
            self.patch_embed = patch_embed_fn(config)
        else:
            # Default: identity (will be overridden by subclasses)
            self.patch_embed = nn.Identity()
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        Args:
            x: (B, C, T, H, W) video tensor
            
        Returns:
            (B, N, D) embedded patches, num_patches
        """
        embeddings = self.patch_embed(x)
        return embeddings, embeddings.shape[1]
    
    def get_num_patches(self) -> Optional[int]:
        if self.patch_embed is not None and hasattr(self.patch_embed, 'num_patches'):
            return self.patch_embed.num_patches
        return self.config.num_patches


class PoseModality(BaseModality):
    """
    Pose modality using linear projection
    """
    def __init__(
        self,
        config: ModalityConfig,
        pose_embed: Optional[nn.Module] = None,
        pose_embed_fn: Optional[Callable] = None,
    ):
        super().__init__(config)
        
        # Use provided pose_embed if available
        if pose_embed is not None:
            self.pose_embed = pose_embed
        # Otherwise create one using the factory function
        elif pose_embed_fn is not None:
            self.pose_embed = pose_embed_fn(config)
        else:
            # Default: identity (will be overridden by subclasses)
            self.pose_embed = nn.Identity()
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        Args:
            x: (B, T, J, D) pose tensor where J is number of joints, D is dimension (3 or 5)

        Returns:
            (B, N, E) embedded poses where N=T (temporal) and E=embed_dim, num_patches
        """
        B, T, J, D = x.shape
        x = x.reshape(B, T, J * D)  # (B, T, J*D) for linear projection
        embeddings = self.pose_embed(x)
        return embeddings, embeddings.shape[1]
    
    def get_num_patches(self) -> Optional[int]:
        if self.pose_embed is not None and hasattr(self.pose_embed, 'num_patches'):
            return self.pose_embed.num_patches
        return self.config.num_patches


class AudioModality(BaseModality):
    """
    Audio modality using spectrogram patch embedding
    """
    def __init__(
        self,
        config: ModalityConfig,
        audio_embed: Optional[nn.Module] = None,
        audio_embed_fn: Optional[Callable] = None,
    ):
        super().__init__(config)
        
        # Use provided audio_embed if available
        if audio_embed is not None:
            self.audio_embed = audio_embed
        # Otherwise create one using the factory function
        elif audio_embed_fn is not None:
            self.audio_embed = audio_embed_fn(config)
        else:
            # Default: identity (will be overridden by subclasses)
            self.audio_embed = nn.Identity()
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        Args:
            x: (B, C, H, W) audio spectrogram tensor
            
        Returns:
            (B, N, D) embedded audio, num_patches
        """
        embeddings = self.audio_embed(x)
        return embeddings, embeddings.shape[1]
    
    def get_num_patches(self) -> Optional[int]:
        if self.audio_embed is not None and hasattr(self.audio_embed, 'num_patches'):
            return self.audio_embed.num_patches
        return self.config.num_patches


class SegMapModality(BaseModality):
    """
    Segmentation map modality using patch embedding
    """
    def __init__(
        self,
        config: ModalityConfig,
        segmap_embed: Optional[nn.Module] = None,
        segmap_embed_fn: Optional[Callable] = None,
    ):
        super().__init__(config)
        
        # Use provided segmap_embed if available
        if segmap_embed is not None:
            self.segmap_embed = segmap_embed
        # Otherwise create one using the factory function
        elif segmap_embed_fn is not None:
            self.segmap_embed = segmap_embed_fn(config)
        else:
            # Default: identity (will be overridden by subclasses)
            self.segmap_embed = nn.Identity()
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        Args:
            x: (B, C, T, H, W) segmentation map tensor
            
        Returns:
            (B, N, D) embedded segmaps, num_patches
        """
        embeddings = self.segmap_embed(x)
        return embeddings, embeddings.shape[1]
    
    def get_num_patches(self) -> Optional[int]:
        if self.segmap_embed is not None and hasattr(self.segmap_embed, 'num_patches'):
            return self.segmap_embed.num_patches
        return self.config.num_patches


class FeaturesModality(BaseModality):
    """
    Pre-extracted feature modality using a linear projection.
    Input: (B, N, D) where N is the number of feature vectors and D is their dimension.
    Each feature vector becomes one transformer token.
    """
    def __init__(
        self,
        config: ModalityConfig,
        features_embed: Optional[nn.Module] = None,
        features_embed_fn: Optional[Callable] = None,
    ):
        super().__init__(config)

        if features_embed is not None:
            self.features_embed = features_embed
        elif features_embed_fn is not None:
            self.features_embed = features_embed_fn(config)
        else:
            self.features_embed = nn.Identity()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """
        Args:
            x: (B, N, D) pre-extracted feature tensor

        Returns:
            (B, N, embed_dim) projected features, num_tokens
        """
        embeddings = self.features_embed(x)
        return embeddings, embeddings.shape[1]

    def get_num_patches(self) -> Optional[int]:
        if self.features_embed is not None and hasattr(self.features_embed, 'num_patches'):
            return self.features_embed.num_patches
        return self.config.num_patches


class MultimodalEmbeddingConcatenator:
    """
    Utility to concatenate embeddings from multiple modalities
    """
    def __init__(self, modalities: Dict[str, BaseModality]):
        self.modalities = modalities
        self.modality_order = list(modalities.keys())
        
    def concatenate(self, embeddings_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Concatenate embeddings from multiple modalities in consistent order
        
        Args:
            embeddings_dict: {modality_name: (B, N, D)} embeddings
            
        Returns:
            (B, N_total, D) concatenated embeddings
        """
        ordered_embeddings = [
            embeddings_dict[name] for name in self.modality_order 
            if name in embeddings_dict
        ]
        
        if not ordered_embeddings:
            raise ValueError("No embeddings provided")
        
        return torch.cat(ordered_embeddings, dim=1)
    
    def get_total_patches(self, embeddings_dict: Dict[str, torch.Tensor]) -> int:
        """Get total number of patches across all modalities"""
        return sum(emb.shape[1] for emb in embeddings_dict.values())

