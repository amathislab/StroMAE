"""
Training hyperparameters and experiment shape (which modalities/heads to train
on, and how) as a single, introspectable dataclass.

``TrainingConfig`` is the counterpart to :class:`~stromae.config.DatasetConfig`:
where ``DatasetConfig`` describes the fixed, physical shape of a dataset on
disk (its file paths, CSV format, how to locate each modality's files),
``TrainingConfig`` describes one experiment run on top of it — which
modalities and output heads to use, their sizes, and every optimizer/schedule
hyperparameter. Two runs against the same physical dataset (e.g. video-only
vs. video+audio+segmap) are the same ``DatasetConfig`` with two different
``TrainingConfig``s.
"""
import typing
from dataclasses import dataclass, field, fields, replace
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class TrainingConfig:
    """Training hyperparameters plus experiment shape (modalities, heads).
    Dataset file paths and physical format live on
    :class:`~stromae.config.DatasetConfig` instead — see
    :class:`~stromae.config.RunConfig` for how the two combine into one run.
    """

    # --- Output / logging ---
    output_dir: Optional[str] = None
    log_dir: Optional[str] = None

    # --- Modalities and output heads (the experiment's shape) ---
    #
    # ``modalities`` lists architecture types only (e.g. ``["video", "audio",
    # "pose"]``). When one type has multiple instances (e.g. three camera
    # views), list their per-instance params under the same type key in
    # ``modality_params`` as a list of dicts, each with a ``"name"`` field::
    #
    #     modalities=["video", "pose"],
    #     modality_params={
    #         "video": [
    #             {"name": "holo", "input_size": 224},
    #             {"name": "side", "input_size": 224, "path_replace": ["hololens", "output0"]},
    #         ],
    #         "pose": {"pose_type": "original", ...},
    #     }
    #
    # When a type has only a single instance, use a plain dict (or omit it
    # entirely) — the instance name then equals the type name.
    modalities: List[str] = field(default_factory=list)
    modality_params: Dict[str, Any] = field(default_factory=dict)

    # Output heads. Each key is both the head name AND the CSV column it
    # reads from, unless overridden with 'csv_column':
    #   "verb": {"metric": "multiclass", "csv_column": "Verb_label"}
    # num_classes is optional — omitted, it's auto-derived from the unique
    # values found in that CSV column across the available splits.
    heads: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    head_weights: Dict[str, float] = field(default_factory=dict)  # loss weights per head

    num_frames: int = 16
    input_size: int = 224

    # --- Video / data ---
    chunk_len: int = -1
    sampling_rate: int = 4
    fps: int = 30
    num_classes_segmap: int = 10

    # --- Model architecture ---
    model: str = 'vit_large_patch16_224'
    tubelet_size: int = 2
    segmap_tubelet_size: int = 2
    segmap_one_hot: bool = False
    melbins: int = 128
    audio_length: int = 512
    with_checkpoint: bool = False
    token_type: str = 'video'
    embed_dim: int = 768
    context_len: int = 4096
    skip_dt_ci_embeddings: bool = False

    # --- Output heads and losses ---
    # Left empty, these are derived from `heads` by resolve_head_settings(): every
    # head in order, BCE for multilabel / CE for multiclass, weighted by head_weights.
    head_idx: List[int] = field(default_factory=list)
    head_losses: List[str] = field(default_factory=list)
    head_loss_weights: List[float] = field(default_factory=list)
    balancing_sampling: bool = False
    balancing_sampling_smoothing: float = 1e-3
    no_class_weights: bool = False

    # --- Training schedule ---
    batch_size: int = 64
    epochs: int = 30
    update_freq: int = 1
    save_ckpt_freq: int = 100
    start_epoch: int = 0
    seed: int = 0

    # --- Regularization and augmentation ---
    drop: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path: float = 0.1
    head_drop_rate: float = 0.0
    color_jitter: float = 0.4
    aa: str = 'rand-m7-n4-mstd0.5-inc1'
    smoothing: float = 0.1
    train_interpolation: str = 'bicubic'
    reprob: float = 0.0
    remode: str = 'pixel'
    recount: int = 1
    resplit: bool = False
    num_sample: int = 2
    num_segment: int = 1

    # --- Optimizer ---
    opt: str = 'adamw'
    opt_eps: float = 1e-8
    opt_betas: Optional[List[float]] = None
    clip_grad: Optional[float] = None
    momentum: float = 0.9
    weight_decay: float = 0.05
    weight_decay_end: Optional[float] = None
    lr: float = 1e-3
    layer_decay: float = 0.75
    extra_decay: float = 1.0

    # --- Learning rate schedule ---
    warmup_lr: float = 1e-8
    min_lr: float = 1e-6
    warmup_epochs: int = 5
    warmup_steps: int = -1

    # --- EMA ---
    model_ema: bool = False
    model_ema_decay: float = 0.9999
    model_ema_force_cpu: bool = False

    # --- Evaluation ---
    crop_pct: Optional[float] = None
    test_num_segments: int = 10
    test_num_crop: int = 3
    eval_only: bool = False
    extract_features: bool = False
    features_output: str = ''
    max_test_samples: Optional[int] = None
    validation_only: bool = False
    disable_eval_during_finetuning: bool = False

    # --- Checkpoint / finetuning ---
    finetune: str = ''
    model_key: str = 'model|module'
    model_prefix: str = ''
    init_scale: float = 0.001
    use_mean_pooling: bool = True
    resume: str = ''
    auto_resume: bool = False
    save_ckpt: bool = True

    # --- Weights & Biases ---
    use_wandb: bool = False
    wandb_project: str = ''
    wandb_entity: str = ''
    wandb_run_name: Optional[str] = None

    # --- Device / distributed ---
    device: str = 'cuda'
    num_workers: int = 10
    pin_mem: bool = True
    world_size: int = 1
    local_rank: int = -1
    dist_on_itp: bool = False
    dist_url: str = 'env://'
    dist_eval: bool = False
    enable_deepspeed: bool = False

    # --- Modality / head helpers (mirror DatasetConfig's, operating on the
    # fields above instead of dataset-shape fields) ---

    def get_modality_instances(self) -> List[Tuple[str, str]]:
        """Return ``[(instance_name, arch_type), ...]`` for every active branch.

        Single-instance types produce one tuple where name == type.
        Multi-instance types (list in modality_params) produce one tuple per
        entry, using the ``"name"`` field as the branch identifier.
        """
        result = []
        for mod_type in self.modalities:
            params = self.modality_params.get(mod_type, {})
            if isinstance(params, list):
                for entry in params:
                    result.append((entry['name'], mod_type))
            else:
                result.append((mod_type, mod_type))
        return result

    def get_instance_params(self, instance_name: str, mod_type: str) -> Dict[str, Any]:
        """Return the params dict for one modality instance (without the ``name`` key)."""
        params = self.modality_params.get(mod_type, {})
        if isinstance(params, list):
            for entry in params:
                if entry.get('name') == instance_name:
                    return {k: v for k, v in entry.items() if k != 'name'}
            return {}
        return params

    def get_modality_type(self, instance_name: str) -> str:
        """Return the architecture type for a given instance name."""
        for name, typ in self.get_modality_instances():
            if name == instance_name:
                return typ
        raise ValueError(f"Modality instance '{instance_name}' not found.")

    def get_csv_column(self, head_name: str) -> str:
        """Return the CSV column name for a head (defaults to the head name itself)."""
        return self.heads[head_name].get('csv_column', head_name)

    def get_num_classes_for_head(self, head_name: str) -> int:
        """Return num_classes for a head. Raises if not yet resolved."""
        if head_name not in self.heads:
            raise ValueError(f"Head '{head_name}' not found in config")
        n = self.heads[head_name].get('num_classes')
        if n is None:
            raise ValueError(
                f"num_classes for head '{head_name}' has not been resolved yet. "
                "Call build_dataset() before creating the model."
            )
        return n

    def get_head_weight(self, head_name: str) -> float:
        """Get loss weight for a head (default 1.0)."""
        return self.head_weights.get(head_name, 1.0)

    def validate(self):
        """Validate the modalities/heads shape, collecting all issues before raising."""
        from stromae.modality import is_modality_registered
        errors = []

        if not self.modalities:
            errors.append("'modalities' is empty — at least one modality must be listed.")
        else:
            for mod_type in self.modalities:
                if not isinstance(mod_type, str):
                    errors.append(f"modality entry {mod_type!r} must be a string.")
                elif not is_modality_registered(mod_type):
                    errors.append(
                        f"modality type '{mod_type}' is not registered. "
                        "Register it in modality_registry.py or check for a typo."
                    )

        for mod_type, params in self.modality_params.items():
            if mod_type not in self.modalities:
                errors.append(
                    f"modality_params has key '{mod_type}' which is not in 'modalities'. "
                    "Remove it or add it to 'modalities'."
                )
            if isinstance(params, list):
                seen_names = set()
                for i, entry in enumerate(params):
                    if not isinstance(entry, dict):
                        errors.append(
                            f"modality_params['{mod_type}'][{i}] must be a dict, got {type(entry).__name__}."
                        )
                        continue
                    if 'name' not in entry:
                        errors.append(
                            f"modality_params['{mod_type}'][{i}] is missing a 'name' key "
                            "(required when using the list form for multiple instances)."
                        )
                    else:
                        n = entry['name']
                        if n in seen_names:
                            errors.append(
                                f"modality_params['{mod_type}'] has duplicate instance name '{n}'."
                            )
                        seen_names.add(n)
                    if 'path_replace' in entry:
                        pr = entry['path_replace']
                        if not (isinstance(pr, (list, tuple)) and len(pr) == 2
                                and all(isinstance(s, str) for s in pr)):
                            errors.append(
                                f"modality_params['{mod_type}']['{entry.get('name', i)}']: "
                                "'path_replace' must be a list of exactly 2 strings [from, to]."
                            )
            elif isinstance(params, dict):
                if mod_type == 'pose':
                    pt = params.get('pose_type')
                    if pt is not None and pt not in ('original', 'wconf'):
                        errors.append(
                            f"modality_params['pose']['pose_type'] must be 'original' or 'wconf', got '{pt}'."
                        )
                    pc = params.get('pose_components')
                    if pc is not None:
                        if not isinstance(pc, list) or not pc:
                            errors.append("modality_params['pose']['pose_components'] must be a non-empty list.")
                        else:
                            valid_components = {'body', 'hand'}
                            bad = [c for c in pc if c not in valid_components]
                            if bad:
                                errors.append(
                                    f"modality_params['pose']['pose_components'] contains unknown "
                                    f"components: {bad}. Valid: {sorted(valid_components)}."
                                )
                if mod_type == 'audio':
                    for key in ('audio_length', 'n_mels'):
                        val = params.get(key)
                        if val is not None and (not isinstance(val, int) or val <= 0):
                            errors.append(
                                f"modality_params['audio']['{key}'] must be a positive integer, got {val!r}."
                            )
                if mod_type == 'segmap':
                    sc = params.get('segmap_chans')
                    if sc is not None and (not isinstance(sc, int) or sc <= 0):
                        errors.append(
                            f"modality_params['segmap']['segmap_chans'] must be a positive integer, got {sc!r}."
                        )
            else:
                errors.append(
                    f"modality_params['{mod_type}'] must be a dict or a list of dicts, "
                    f"got {type(params).__name__}."
                )

        if not self.heads:
            errors.append("'heads' is empty — at least one output head must be defined.")
        else:
            valid_metrics = {'multiclass', 'multilabel'}
            for head_name, head_cfg in self.heads.items():
                if not isinstance(head_cfg, dict):
                    errors.append(f"heads['{head_name}'] must be a dict, got {type(head_cfg).__name__}.")
                    continue
                if 'metric' not in head_cfg:
                    errors.append(f"heads['{head_name}'] is missing required field 'metric'.")
                elif head_cfg['metric'] not in valid_metrics:
                    errors.append(
                        f"heads['{head_name}']['metric'] must be one of {sorted(valid_metrics)}, "
                        f"got '{head_cfg['metric']}'."
                    )
                nc = head_cfg.get('num_classes')
                if nc is not None and (not isinstance(nc, int) or nc <= 0):
                    errors.append(
                        f"heads['{head_name}']['num_classes'] must be a positive integer, got {nc!r}."
                    )
                csv_col = head_cfg.get('csv_column')
                if csv_col is not None and not isinstance(csv_col, str):
                    errors.append(
                        f"heads['{head_name}']['csv_column'] must be a string, got {type(csv_col).__name__}."
                    )

        for hw_name in self.head_weights:
            if hw_name not in self.heads:
                errors.append(f"head_weights has key '{hw_name}' which is not defined in 'heads'.")
            w = self.head_weights[hw_name]
            if not isinstance(w, (int, float)) or w <= 0:
                errors.append(f"head_weights['{hw_name}'] must be a positive number, got {w!r}.")

        if not isinstance(self.num_frames, int) or self.num_frames <= 0:
            errors.append(f"'num_frames' must be a positive integer, got {self.num_frames!r}.")
        if not isinstance(self.input_size, int) or self.input_size <= 0:
            errors.append(f"'input_size' must be a positive integer, got {self.input_size!r}.")

        if errors:
            bullet_list = "\n".join(f"  • {e}" for e in errors)
            raise ValueError(f"TrainingConfig has {len(errors)} validation error(s):\n{bullet_list}")

    def resolve_head_settings(self) -> "TrainingConfig":
        """Return a copy with empty head_idx / head_losses / head_loss_weights
        derived from ``heads``, after checking each loss suits its head's metric.
        """
        names = list(self.heads)
        head_idx = self.head_idx or list(range(len(names)))
        bad = [i for i in head_idx if not 0 <= i < len(names)]
        if bad:
            raise ValueError(f"head_idx {bad} out of range for heads {names}.")
        metrics = [self.heads[names[i]].get('metric') for i in head_idx]
        head_losses = self.head_losses or [
            'binary_cross_entropy' if m == 'multilabel' else 'cross_entropy' for m in metrics
        ]
        head_loss_weights = self.head_loss_weights or [self.get_head_weight(names[i]) for i in head_idx]
        if len(head_losses) != len(head_idx) or len(head_loss_weights) != len(head_idx):
            raise ValueError(
                f"head_losses ({len(head_losses)}) and head_loss_weights ({len(head_loss_weights)}) "
                f"must each have one entry per trained head ({len(head_idx)}: {[names[i] for i in head_idx]})."
            )
        for i, loss, metric in zip(head_idx, head_losses, metrics):
            if loss == 'binary_cross_entropy' and metric == 'multiclass':
                raise ValueError(
                    f"head '{names[i]}' is multiclass but uses binary_cross_entropy; use cross_entropy."
                )
            if loss == 'cross_entropy' and metric == 'multilabel' and not self.no_class_weights:
                print(
                    f"WARNING: head '{names[i]}' is multilabel but uses cross_entropy with class "
                    "weights on. The multilabel class weights (up to 20x) are fed to CE's weight= "
                    "and destabilise training. Set no_class_weights: true, or use binary_cross_entropy."
                )
        return replace(self, head_idx=head_idx, head_losses=head_losses,
                       head_loss_weights=head_loss_weights)

    @classmethod
    def from_file(cls, path: str, base: "TrainingConfig" = None) -> "TrainingConfig":
        """Load a partial field-override mapping from a YAML/JSON file and apply
        it on top of ``base`` (a fresh ``TrainingConfig()`` if not given).
        """
        from pathlib import Path as _Path
        import json as _json

        p = _Path(path)
        suffix = p.suffix.lower()
        if suffix in ('.yaml', '.yml'):
            try:
                import yaml
            except ImportError:
                raise ImportError(
                    "PyYAML is required for .yaml config files. Install it with: pip install pyyaml"
                )
            with open(p) as f:
                data = yaml.safe_load(f) or {}
        elif suffix == '.json':
            with open(p) as f:
                data = _json.load(f)
        else:
            raise ValueError(f"Unsupported config file extension '{suffix}'. Use .yaml, .yml, or .json.")

        try:
            return cls.from_dict(data, base=base)
        except ValueError as e:
            raise ValueError(f"{e} (in {path})") from e

    @classmethod
    def from_dict(cls, data: dict, base: "TrainingConfig" = None) -> "TrainingConfig":
        """Apply a partial field-override mapping on top of ``base`` (a fresh
        ``TrainingConfig()`` if not given).
        """
        valid_fields = {f.name for f in fields(cls)}
        unknown = set(data) - valid_fields
        if unknown:
            raise ValueError(f"Unknown TrainingConfig field(s): {sorted(unknown)}")
        hints = typing.get_type_hints(cls)
        coerced = {k: _coerce_value(k, v, hints[k]) for k, v in data.items()}
        return replace(base or cls(), **coerced)


def _unwrap_optional(tp):
    """Optional[X] -> X; anything else unchanged."""
    if typing.get_origin(tp) is typing.Union:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def _coerce_value(field_name: str, value, expected_type):
    """Coerce a YAML-parsed value to match a dataclass field's declared type.

    PyYAML's safe_load only resolves scientific notation as a float when it
    contains a decimal point (``1.0e-5``) — bare notation like ``1e-5``
    parses as a plain string instead, which then silently propagates until
    it fails far from the actual mistake (e.g. a TypeError deep inside a
    sampler doing arithmetic on it). Catch that here, at load time, instead.
    """
    expected_type = _unwrap_optional(expected_type)
    origin = typing.get_origin(expected_type)

    if origin is list:
        item_types = typing.get_args(expected_type)
        if item_types and item_types[0] in (float, int) and isinstance(value, list):
            return [_coerce_value(field_name, v, item_types[0]) for v in value]
        return value

    if expected_type in (float, int) and isinstance(value, str):
        try:
            return expected_type(value)
        except ValueError:
            raise ValueError(
                f"field '{field_name}' expects a {expected_type.__name__} but got the string "
                f"{value!r} — if this is meant to be a number, PyYAML requires a decimal point "
                f"in scientific notation (e.g. 1.0e-5, not 1e-5)."
            )
    return value
