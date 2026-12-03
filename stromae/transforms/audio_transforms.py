"""
audio_augmentation.py

This module provides utility functions for audio data augmentation.

roll_mag_aug is adapted from AudioMAE's data loader
(https://github.com/facebookresearch/AudioMAE, CC BY-NC 4.0).
"""

import numpy as np
import torch

def roll_mag_aug(waveform: torch.Tensor) -> torch.Tensor:
    """
    Apply random rolling and magnitude augmentation to an audio waveform.

    Args:
        waveform (tensor): Audio waveform.

    Returns:
        tensor: Augmented waveform.
    """
    waveform = waveform.numpy()
    idx = np.random.randint(len(waveform))
    rolled_waveform = np.roll(waveform, idx)
    mag = np.random.beta(10, 10) + 0.5
    return torch.Tensor(rolled_waveform * mag)