"""
Base output head class for classification, regression, etc.
"""
from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Tuple
import torch
import torch.nn as nn


@dataclass
class HeadConfig:
    """Configuration for an output head"""
    name: str
    head_type: str  # 'classification', 'regression', 'multilabel', etc.
    num_classes: int
    embed_dim: int = 768
    dropout_rate: float = 0.0
    description: str = ""


class BaseHead(nn.Module):
    """
    Base class for output heads.
    
    A head produces a specific output (classification, regression, etc.)
    """
    
    def __init__(self, config: HeadConfig):
        super().__init__()
        self.config = config
        self.name = config.name
        self.head_type = config.head_type
        self.num_classes = config.num_classes
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute head output.
        
        Args:
            x: (B, D) input features from transformer
            
        Returns:
            Head-specific output
        """
        raise NotImplementedError("Subclasses must implement forward()")
    
    def get_loss_fn(self) -> Optional[nn.Module]:
        """Get the loss function for this head"""
        return None


class ClassificationHead(BaseHead):
    """
    Simple classification head (linear layer + optional dropout)
    """
    
    def __init__(self, config: HeadConfig):
        super().__init__(config)
        
        layers = []
        if config.dropout_rate > 0:
            layers.append(nn.Dropout(config.dropout_rate))
        layers.append(nn.Linear(config.embed_dim, config.num_classes))
        
        self.head = nn.Sequential(*layers)
        self._loss_fn = nn.BCEWithLogitsLoss() #CHANGE FOR MULTICLASS CROSSENTROPY IF NEEDED
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, D) features
            
        Returns:
            (B, C) logits where C is num_classes
        """
        return self.head(x)
    
    def get_loss_fn(self) -> nn.Module:
        return self._loss_fn


class MultiHeadConfig:
    """
    Configuration for multiple output heads
    """
    
    def __init__(self, heads: Dict[str, HeadConfig]):
        """
        Args:
            heads: {head_name: HeadConfig}
        """
        self.heads = heads
        self.head_names = list(heads.keys())
        
    def get_head_names(self) -> List[str]:
        """Get list of head names in order"""
        return self.head_names
    
    def get_head_config(self, name: str) -> HeadConfig:
        """Get config for a specific head"""
        if name not in self.heads:
            raise ValueError(f"Unknown head: {name}. Available: {self.head_names}")
        return self.heads[name]


class MultiHeadOutput(nn.ModuleDict):
    """
    Container for multiple output heads
    """
    
    def __init__(self, heads: Dict[str, BaseHead]):
        """
        Args:
            heads: {head_name: BaseHead instance}
        """
        super().__init__(heads)
        self.head_names = list(heads.keys())
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute outputs from all heads
        
        Args:
            x: (B, D) features
            
        Returns:
            {head_name: output}
        """
        outputs = {}
        for name, head in self.items():
            outputs[name] = head(x)
        return outputs
    
    def compute_losses(
        self, 
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute losses for all heads
        
        Args:
            outputs: {head_name: logits}
            targets: {head_name: labels}
            weights: {head_name: weight} for weighted loss combination
            
        Returns:
            {head_name: loss_value} and 'total' key for combined loss
        """
        losses = {}
        total_loss = 0.0
        
        weights = weights or {name: 1.0 for name in self.head_names}
        
        for name in self.head_names:
            if name not in outputs or name not in targets:
                continue
            
            head = self[name]
            loss_fn = head.get_loss_fn()
            if loss_fn is not None:
                loss = loss_fn(outputs[name], targets[name])
                losses[name] = loss
                total_loss = total_loss + weights[name] * loss
        
        losses['total'] = total_loss
        return losses
    
    def get_head_names(self) -> List[str]:
        """Get head names in order"""
        return self.head_names


def create_single_head(
    head_name: str,
    head_type: str = 'classification',
    num_classes: int = 1000,
    embed_dim: int = 768,
    dropout_rate: float = 0.0
) -> BaseHead:
    """
    Utility function to create a single head
    """
    config = HeadConfig(
        name=head_name,
        head_type=head_type,
        num_classes=num_classes,
        embed_dim=embed_dim,
        dropout_rate=dropout_rate
    )
    
    if head_type in ['classification', 'multilabel']:
        return ClassificationHead(config)
    else:
        raise ValueError(f"Unknown head type: {head_type}")


def create_multi_head(
    heads_config: Dict[str, Dict[str, Any]],
    embed_dim: int = 768
) -> MultiHeadOutput:
    """
    Utility function to create multiple heads
    
    Args:
        heads_config: {
            head_name: {
                'num_classes': int,
                'head_type': str (default: 'classification'),
                'dropout_rate': float (default: 0.0)
            }
        }
        embed_dim: embedding dimension
        
    Returns:
        MultiHeadOutput instance with all heads
    """
    heads = {}
    
    for head_name, config_dict in heads_config.items():
        head_type = config_dict.get('head_type', 'classification')
        num_classes = config_dict.get('num_classes')
        dropout_rate = config_dict.get('dropout_rate', 0.0)
        
        if num_classes is None:
            raise ValueError(f"num_classes required for head '{head_name}'")
        
        config = HeadConfig(
            name=head_name,
            head_type=head_type,
            num_classes=num_classes,
            embed_dim=embed_dim,
            dropout_rate=dropout_rate
        )
        
        if head_type == 'classification':
            heads[head_name] = ClassificationHead(config)
        elif head_type == 'multilabel':
            heads[head_name] = ClassificationHead(config)
        else:
            raise ValueError(f"Unknown head type: {head_type}")
    
    return MultiHeadOutput(heads)
