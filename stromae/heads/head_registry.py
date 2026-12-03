"""
Head registry for managing available output heads
"""
from typing import Dict, Type, Optional
from .base_head import BaseHead, HeadConfig


class HeadRegistry:
    """
    Registry for head configurations and classes
    """
    _heads: Dict[str, Type[BaseHead]] = {}
    _configs: Dict[str, HeadConfig] = {}
    
    @classmethod
    def register(cls, name: str, head_class: Type[BaseHead], config: Optional[HeadConfig] = None):
        """Register a head"""
        cls._heads[name] = head_class
        if config:
            cls._configs[name] = config
    
    @classmethod
    def get_head_class(cls, name: str) -> Type[BaseHead]:
        """Get head class by name"""
        if name not in cls._heads:
            raise ValueError(f"Unknown head: {name}. Available: {list(cls._heads.keys())}")
        return cls._heads[name]
    
    @classmethod
    def get_config(cls, name: str) -> Optional[HeadConfig]:
        """Get head config by name"""
        return cls._configs.get(name)
    
    @classmethod
    def list_heads(cls) -> list:
        """List all registered heads"""
        return list(cls._heads.keys())
    
    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check if head is registered"""
        return name in cls._heads


# Global registry instance
_global_registry = HeadRegistry()


def register_head(name: str, head_class: Type[BaseHead] = None, config: Optional[HeadConfig] = None):
    """
    Decorator to register a head
    
    Usage:
        @register_head('my_head')
        class MyHead(BaseHead):
            ...
    """
    def decorator(cls):
        _global_registry.register(name, cls, config)
        return cls
    
    if head_class is not None:
        return decorator(head_class)
    return decorator


def get_head(name: str) -> Type[BaseHead]:
    """Get registered head class"""
    return _global_registry.get_head_class(name)


def list_heads() -> list:
    """List all registered heads"""
    return _global_registry.list_heads()


def is_head_registered(name: str) -> bool:
    """Check if head is registered"""
    return _global_registry.is_registered(name)


# Pre-register common heads
from .base_head import ClassificationHead

register_head('classification', ClassificationHead, HeadConfig(
    name='classification',
    head_type='classification',
    num_classes=1000,
    description='Standard classification head'
))
