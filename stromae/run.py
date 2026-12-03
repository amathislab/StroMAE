"""
The public entry point to stromae: ``init()`` and the ``Run`` object it
returns. This is the ONLY Python surface most users should ever touch —
``TrainingConfig``/``DatasetConfig``/``RunConfig`` and the lower-level
``finetuning`` module are internal implementation details that ``Run``
builds on top of.

    opt = stromae.init(path_config="my_run.yaml")
    for lr in [1e-4, 5e-5, 1e-5]:
        opt.update_params(lr=lr)
        opt.finetune()

Deliberately import-light: constructing a ``Run`` and calling
``update_params()`` never touches torch/timm/deepspeed — only ``finetune()``
pulls in the heavy training machinery, and only at the moment it's called.
"""
import dataclasses
import glob
import os
import re
from pathlib import Path

from .config.dataset_configs import DatasetConfig
from .config.run_config import RunConfig
from .config.training_config import TrainingConfig

_RUN_DIR_RE = re.compile(r"run_(\d+)$")


class Run:
    """A stateful handle on one training configuration. Never constructed
    directly — use :func:`init`.
    """

    def __init__(self, dataset: DatasetConfig, training: TrainingConfig):
        self._dataset = dataset
        self._config = training
        self._base_output_dir = training.output_dir
        self._next_run_idx = self._scan_existing_run_dirs()

    @property
    def config(self) -> TrainingConfig:
        """Read-only view of the current training configuration."""
        return self._config

    def _scan_existing_run_dirs(self) -> int:
        """Cross-process safe: resume the run_NNNN counter after whatever the
        highest existing subdirectory already is, so re-running the same
        sweep script in a fresh process never overwrites a prior invocation's
        runs.
        """
        if not self._base_output_dir:
            return 1
        highest = 0
        for entry in glob.glob(os.path.join(self._base_output_dir, "run_*")):
            match = _RUN_DIR_RE.search(os.path.basename(entry))
            if match:
                highest = max(highest, int(match.group(1)))
        return highest + 1

    def update_params(self, **kwargs) -> "Run":
        """Update one or more training hyperparameters in place. Validates
        against the same fields as every other config-loading path in
        stromae (unknown fields raise ``ValueError``). Returns ``self``.
        """
        self._config = TrainingConfig.from_dict(kwargs, base=self._config)
        if 'output_dir' in kwargs:
            self._base_output_dir = self._config.output_dir
            self._next_run_idx = self._scan_existing_run_dirs()
        return self

    def finetune(self) -> dict:
        """Run one training job using the current configuration, writing to
        a fresh, automatically-numbered subdirectory under ``output_dir`` so
        consecutive calls (e.g. a hyperparameter sweep) never collide.

        Returns a dict of every hyperparameter used for this run (including
        the resolved dataset and output directory) — collect these across a
        sweep loop for a results table.
        """
        if not self._base_output_dir:
            raise ValueError(
                "output_dir must be set (via the training: section of your config file, "
                "update_params(output_dir=...), or init(..., output_dir=...)) before calling "
                "finetune() — required so each run gets its own unique subdirectory instead of "
                "risking silent checkpoint overwrites."
            )
        run_dir = os.path.join(self._base_output_dir, f"run_{self._next_run_idx:04d}")
        self._next_run_idx += 1
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        run_config = dataclasses.replace(self._config, output_dir=run_dir)

        from .finetuning import main  # lazy: keeps Run/init import-light
        return main(dataset_config=self._dataset, training_config=run_config)


def init(path_config: str, **overrides) -> Run:
    """Load a run configuration file and return a ready-to-train :class:`Run`.

    ``path_config`` is a YAML/JSON file with ``dataset:`` and ``training:``
    sections — see :class:`~stromae.config.RunConfig` for the exact format.

    Any extra keyword argument is applied the same way ``update_params()``
    would apply it, so ``init(path_config=..., lr=1e-4)`` works directly.
    """
    run_cfg = RunConfig.from_file(path_config)
    run = Run(dataset=run_cfg.dataset, training=run_cfg.training)
    if overrides:
        run.update_params(**overrides)
    return run
