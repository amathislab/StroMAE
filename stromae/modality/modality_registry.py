"""
Modality registry for managing available modalities
"""
from typing import Dict, Type, Optional
from .base_modality import BaseModality, ModalityConfig


class ModalityRegistry:
    """
    Registry for modality configurations and classes
    """
    _modalities: Dict[str, Type[BaseModality]] = {}
    _configs: Dict[str, ModalityConfig] = {}
    
    @classmethod
    def register(cls, name: str, modality_class: Type[BaseModality], config: Optional[ModalityConfig] = None):
        """Register a modality"""
        cls._modalities[name] = modality_class
        if config:
            cls._configs[name] = config
    
    @classmethod
    def get_modality_class(cls, name: str) -> Type[BaseModality]:
        """Get modality class by name"""
        if name not in cls._modalities:
            raise ValueError(f"Unknown modality: {name}. Available: {list(cls._modalities.keys())}")
        return cls._modalities[name]
    
    @classmethod
    def get_config(cls, name: str) -> Optional[ModalityConfig]:
        """Get modality config by name"""
        return cls._configs.get(name)
    
    @classmethod
    def list_modalities(cls) -> list:
        """List all registered modalities"""
        return list(cls._modalities.keys())
    
    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check if modality is registered"""
        return name in cls._modalities


# Global registry instance
_global_registry = ModalityRegistry()


def register_modality(name: str, modality_class: Type[BaseModality] = None, config: Optional[ModalityConfig] = None):
    """
    Decorator to register a modality
    
    Usage:
        @register_modality('my_modality')
        class MyModality(BaseModality):
            ...
    """
    def decorator(cls):
        _global_registry.register(name, cls, config)
        return cls
    
    if modality_class is not None:
        return decorator(modality_class)
    return decorator


def get_modality(name: str) -> Type[BaseModality]:
    """Get registered modality class"""
    return _global_registry.get_modality_class(name)


def list_modalities() -> list:
    """List all registered modalities"""
    return _global_registry.list_modalities()


def is_modality_registered(name: str) -> bool:
    """Check if modality is registered"""
    return _global_registry.is_registered(name)


def get_modality_type(name: str) -> str:
    """Return the modality_type string for a registered modality (e.g. 'video', 'pose', 'audio')"""
    config = _global_registry.get_config(name)
    if config is not None:
        return config.modality_type
    raise ValueError(f"Unknown modality: {name}. Available: {_global_registry.list_modalities()}")


# Pre-register common modalities
from .base_modality import VideoModality, PoseModality, AudioModality, SegMapModality, FeaturesModality

register_modality('video', VideoModality, ModalityConfig(
    name='video',
    modality_type='video',
    description='RGB video frames (any camera view; instances named via modality_params)'
))

register_modality('pose', PoseModality, ModalityConfig(
    name='pose',
    modality_type='pose',
    description='Pose keypoints (body, hand, eye)'
))
register_modality('audio', AudioModality, ModalityConfig(
    name='audio', modality_type='audio', description='Audio spectrogram'
))
register_modality('segmap', SegMapModality, ModalityConfig(
    name='segmap', modality_type='segmap', description='Segmentation Maps'
))
register_modality('features', FeaturesModality, ModalityConfig(
    name='features', modality_type='features', description='Pre-extracted feature vectors'
))
