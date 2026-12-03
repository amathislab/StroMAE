# Configuration system
from pathlib import Path

from .dataset_configs import DatasetConfig
from .training_config import TrainingConfig
from .run_config import RunConfig

_EXAMPLE_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def example_config(name: str) -> Path:
    """Path of a YAML config shipped with the package, e.g. ``example_config("mammalps_vas")``."""
    path = _EXAMPLE_CONFIG_DIR / f"{name}.yaml"
    if not path.is_file():
        available = sorted(p.stem for p in _EXAMPLE_CONFIG_DIR.glob("*.yaml"))
        raise FileNotFoundError(f"No example config '{name}'. Available: {available}")
    return path


__all__ = [
    'DatasetConfig',
    'TrainingConfig',
    'RunConfig',
    'example_config',
]
