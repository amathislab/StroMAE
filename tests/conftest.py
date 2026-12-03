"""
conftest.py — pytest session setup.

Mocks `timm` before any stromae import so that config, dataset, and model
tests all work without installing the full timm package.  The mock satisfies
the three symbols imported by modeling_finetune:
  drop_path, to_2tuple, trunc_normal_  (timm.models.layers)
  register_model                        (timm.models.registry)
"""
import sys
import types
import csv

import numpy as np
import pytest


def _install_timm_mock():
    timm = types.ModuleType("timm")
    models = types.ModuleType("timm.models")
    layers = types.ModuleType("timm.models.layers")
    registry = types.ModuleType("timm.models.registry")

    layers.drop_path = lambda x, drop_prob=0.0, training=False: x
    layers.to_2tuple = lambda x: (x, x) if not isinstance(x, (tuple, list)) else tuple(x)
    layers.trunc_normal_ = lambda tensor, mean=0.0, std=1.0, a=-2.0, b=2.0: tensor
    registry.register_model = lambda fn: fn

    timm.models = models
    models.layers = layers
    models.registry = registry

    sys.modules.setdefault("timm", timm)
    sys.modules.setdefault("timm.models", models)
    sys.modules.setdefault("timm.models.layers", layers)
    sys.modules.setdefault("timm.models.registry", registry)


def _install_optional_mocks():
    """Mock heavy optional C-extension dependencies that are not installed."""
    # decord — video decoding; mocked so video_reader.py can be imported
    if "decord" not in sys.modules:
        decord = types.ModuleType("decord")
        decord.VideoReader = object
        decord.cpu = lambda idx=0: None
        sys.modules["decord"] = decord

    # cv2 — OpenCV; used in stromae/utils/functional.py for resize
    if "cv2" not in sys.modules:
        cv2 = types.ModuleType("cv2")
        cv2.INTER_LINEAR = 1
        cv2.INTER_NEAREST = 0
        cv2.resize = lambda img, size, interpolation=1: img  # identity fallback
        sys.modules["cv2"] = cv2

    # tensorboardX — used in utils.py; not needed for unit tests
    if "tensorboardX" not in sys.modules:
        tbx = types.ModuleType("tensorboardX")
        tbx.SummaryWriter = object
        sys.modules["tensorboardX"] = tbx

    # timm.utils — only get_state_dict is used in utils.py
    if "timm.utils" not in sys.modules:
        timm_utils = types.ModuleType("timm.utils")
        timm_utils.get_state_dict = lambda model, unwrap_fn=None: model.state_dict()
        sys.modules["timm.utils"] = timm_utils

    # timm.optim — stub optimizers used in optim_factory.py
    import torch.nn as _nn
    _optim_map = {
        "adafactor":  "Adafactor",
        "adahessian": "Adahessian",
        "adamp":      "AdamP",
        "lookahead":  "Lookahead",
        "nadam":      "Nadam",
        "novograd":   "NovoGrad",
        "nvnovograd": "NvNovoGrad",
        "radam":      "RAdam",
        "rmsprop_tf": "RMSpropTF",
        "sgdp":       "SGDP",
    }
    timm_optim = types.ModuleType("timm.optim")
    for _modname, _clsname in _optim_map.items():
        _mod = types.ModuleType(f"timm.optim.{_modname}")
        _cls = type(_clsname, (_nn.Module,), {})
        setattr(_mod, _clsname, _cls)
        setattr(timm_optim, _clsname, _cls)
        sys.modules[f"timm.optim.{_modname}"] = _mod
    sys.modules.setdefault("timm.optim", timm_optim)


_install_timm_mock()
_install_optional_mocks()


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def tiny_video_config():
    """A minimal (DatasetConfig, TrainingConfig) pair for a video-only run."""
    from stromae.config.dataset_configs import DatasetConfig
    from stromae.config.training_config import TrainingConfig
    dataset_cfg = DatasetConfig()
    training_cfg = TrainingConfig(
        modalities=["video"],
        modality_params={"video": {"input_size": 32}},
        heads={"verb": {"metric": "multiclass", "num_classes": 3}},
        head_weights={"verb": 1.0},
        num_frames=4,
        input_size=32,
    )
    return dataset_cfg, training_cfg


@pytest.fixture
def tiny_csv(tmp_path):
    """3-row CSV using frame indices so no FPS arithmetic is needed."""
    csv_file = tmp_path / "train.csv"
    rows = [
        {"video_path": "clip_a.mp4", "start_frame": "0",  "end_frame": "16", "verb": "cut"},
        {"video_path": "clip_b.mp4", "start_frame": "0",  "end_frame": "16", "verb": "pour"},
        {"video_path": "clip_a.mp4", "start_frame": "16", "end_frame": "32", "verb": "cut"},
    ]
    with open(csv_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path
