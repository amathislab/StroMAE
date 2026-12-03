# Running a Custom Experiment : Tutorial

This guide explains how to set up a fine-tuning experiment from scratch using `stromae`, the flexible multimodal StroMAE framework. The framework is fully data-driven: you write one YAML config and three CSV files, then point `stromae.init()` at it. You do not need to touch the model or the dataset loader for standard use cases.

The package's public API is deliberately small: `stromae.init(path_config)` returns a `Run` object with two methods, `update_params(**kwargs)` and `finetune()`. Everything else described below — the config file's fields, the underlying `DatasetConfig`/`TrainingConfig` classes — is what `init()`/`Run` are built on top of, still fully documented here since you need it to *write* a config file, but no longer something you import or call directly.

---

## Concepts

**Modality** : one input stream per sample. Each modality has its own embedding branch in the model. `modalities` in the config lists architecture types only:

| Type | What it is | Path field (`dataset:` key) |
|---|---|---|
| `video` | RGB video clip (any camera view) | `video_path` |
| `audio` | `.wav` → mel filterbank | `audio_path` |
| `segmap` | Segmentation map (`.mp4`, `.npy`, or `.npz`) | `segmap_path` |
| `pose` | 3D skeleton from chunk `.npy` files | `pose_path` |
| `features` | Pre-extracted feature vectors (`.npy`) | `features_path` |

When you have **multiple instances of the same type** (for example three camera views), list the type once in `modalities` and give each instance a `name` inside `modality_params`, see Step 2. Each named instance gets its own independent embedding branch in the model.

**Head** : one classification output. A single run can train multiple heads simultaneously (for example verb + noun, or action + species). Each head reads its labels from a specific CSV column and has its own loss and metric.

**DatasetConfig** vs **TrainingConfig** : `DatasetConfig` describes the fixed, physical shape of a dataset — where its files live and how to parse its annotation CSV. It has no identity or name of its own; any dataset works the same way, whether it's one you've used before or a brand new one. `TrainingConfig` describes one experiment run on top of it: which modalities and heads to use, their sizes, and every optimizer/schedule hyperparameter. Two runs against the same dataset (video-only vs. video+audio+segmap) are the same `DatasetConfig` with two different `TrainingConfig`s. For the common case — a config file whose paths are already correct for your machine — write a YAML file with a `dataset:` section and a `training:` section (see Step 2/3) and `stromae.init(path_config=...)` builds both for you, with `init(..., **overrides)`/`opt.update_params(**kwargs)` free to adjust `training:` fields afterwards. Those overrides cannot reach `dataset:` fields, though: if you need to point a checked-in config at your own real paths, load it with `RunConfig.from_file(...)`, override both halves with `dataclasses.replace(...)`, and construct `Run(dataset=..., training=...)` directly — see the example scripts (`stromae-examples <dir>` copies them out) and the README's "Ready-to-run example scripts" section.

---

## Step 1 : Prepare your data

See **[DATASET.md](DATASET.md)** for the full reference on CSV format, label encoding, and file layout for each modality.

The short version:

1. Create `train.csv` (and optionally `val.csv`, `test.csv`) in a folder that will be `anno_path`.
2. Each CSV needs at minimum: `video_path`, `start_s`, `end_s`, and one label column per head.
3. For non-video modalities, either add explicit path columns to the CSV (`pose_path`, `audio_path`, `segmap_path`) or set `path_inference` in the config, see [DATASET.md § Path resolution](DATASET.md#path-resolution-for-non-video-modalities).

---

## Step 2 : Write your run config

One YAML file, two sections: `dataset:` (where this dataset's files live) and `training:` (modalities, heads, and every hyperparameter).

```yaml
# my_run.yaml
dataset:
  video_path: /path/to/video/root
  anno_path:  /path/to/annotations

training:
  modalities: [video, pose]
  modality_params:
    video:
      input_size: 224                # single camera view, no name needed
    pose:
      pose_type: wconf                # "wconf" (5 dims) or "original" (3 dims)
      pose_components: [body]         # "body" (17 joints) and/or "hand" (42 joints)
  heads:
    verb:
      metric: multiclass              # num_classes omitted → auto-derived from CSV
    noun:
      metric: multiclass
      csv_column: Noun_label          # CSV column name if it differs from the head name
  head_weights: {verb: 1.0, noun: 1.0}
  num_frames: 16
  output_dir: /path/to/output
  # ... see Step 3 for the full hyperparameter list
```

```python
import stromae
opt = stromae.init(path_config="my_run.yaml")
opt.finetune()
```

There's no dataset identity to declare — `dataset:` is just the set of path/format fields this particular run needs (paths, `path_inference`, `audio_mode`, `csv_delimiter`), every one of them optional, and every one already defaulted to a sensible value if omitted. `stromae-examples <dir>` copies the configs that ship with the package (ESK, MammAlps and a synthetic toy dataset) into `<dir>/configs`.

### Config field reference

**`dataset:` section** (`DatasetConfig` fields):

| Field | Type | Default | Description |
|---|---|---|---|
| `video_path` / `anno_path` / `crop_path` / `audio_path` / `segmap_path` / `pose_path` / `features_path` | `str` | `None` | Where this dataset's files live on disk |
| `audio_mode` | `str` | `"clip"` | `"clip"` or `"timestamp"` |
| `path_inference` | `str` | `None` | `None` (explicit CSV columns), `"dirname"`, or `"subject_session"` — see [DATASET.md](DATASET.md) |
| `csv_delimiter` | `str` | `","` | CSV delimiter |

**`training:` section** (`TrainingConfig` fields — the modality/head ones):

| Field | Type | Default | Description |
|---|---|---|---|
| `modalities` | `list[str]` | `[]` | Ordered list of architecture types to use (e.g. `["video", "audio", "pose"]`) |
| `modality_params` | `dict` | `{}` | Keyed by type. Value is a dict (single instance) or a list of dicts with a `"name"` field (multiple instances of the same type) |
| `heads` | `dict` | `{}` | Head name → `{metric, [num_classes], [csv_column]}` |
| `head_weights` | `dict` | `{}` | Per-head loss multiplier (default 1.0) |
| `num_frames` | `int` | `16` | Frames sampled per clip |
| `input_size` | `int` | `224` | Default spatial resolution |

Every other optimizer/schedule/logging field also lives under `training:` — see [Step 3](#step-3--launch-the-training).

**Head fields:**

| Field | Required | Description |
|---|---|---|
| `metric` | yes | `"multiclass"` (cross-entropy) or `"multilabel"` (BCE per class) |
| `num_classes` | no | If omitted, auto-derived from unique label values in the CSVs |
| `csv_column` | no | CSV column to read labels from; defaults to the head name |

**`modality_params` for `features` instances:**

| Key | Default | Description |
|---|---|---|
| `features_dim` | `768` | Dimension `D` of the input feature vectors |
| `num_features` | `1` | Number of feature vectors per clip (tokens fed to the transformer) |

The framework loads `{features_path}/{video_path_no_ext}.npy` for each CSV row. The array must have shape `(D,)` (single vector, treated as 1 token) or `(N, D)` (N tokens). `features_dim` must match `D`.

---

**`modality_params` for `video` instances:**

For a **single** camera view, the value is a plain dict:
```yaml
modality_params:
  video: {input_size: 224}
```

For **multiple** camera views, the value is a list; each entry needs a `"name"` that identifies the branch:
```yaml
modality_params:
  video:
    - {name: cam1, input_size: 224}
    - {name: cam2, input_size: 224, path_replace: [cam1, cam2]}
    - {name: cam3, input_size: 112, root_kwarg: crop_path, path_mode: index, spatial_crop: left_half}
```

Available per-instance keys:

| Key | Description |
|---|---|
| `name` | Branch identifier (required when using the list form) |
| `input_size` | Spatial resolution fed to the patch embedder |
| `path_replace` | `[from, to]` string replacement applied to `video_path` |
| `root_kwarg` | Which `dataset:` path field to use as the file root (per example `crop_path`) |
| `path_mode` | `"index"` : use the CSV `index` column as the filename |
| `spatial_crop` | `"left_half"` : crop the left half of the loaded frames |

---

## Step 3 : Launch the training

### The `stromae.init()` API (recommended)

```python
import stromae

opt = stromae.init(path_config="my_run.yaml")
opt.finetune()
```

A fuller `training:` section, showing the common hyperparameters:

```yaml
# my_run.yaml
dataset:
  video_path:   /path/to/video/root
  audio_path:   /path/to/audio/root
  segmap_path:  /path/to/segmap/root
  anno_path:    /path/to/annotations

training:
  modalities: [video, audio, segmap]
  modality_params:
    video:  {input_size: 224}
    audio:  {input_size: 224, n_mels: 128, audio_length: 512}
    segmap: {input_size: 224, segmap_chans: 3}
  heads:
    verb:    {metric: multiclass}
    subject: {metric: multilabel, csv_column: Subject_label}
  head_weights: {verb: 1.0, subject: 2.0}

  output_dir: /path/to/output
  model: vit_base_patch16_224
  finetune: /path/to/pretrained/vit_b_hybrid_pt_800e.pth

  batch_size: 8
  epochs: 50
  warmup_epochs: 5
  lr: 5e-4
  min_lr: 5e-6
  layer_decay: 0.75
  weight_decay: 0.05
  clip_grad: 1.0
  drop_path: 0.1
  color_jitter: 0.4

  head_idx: [0, 1]
  head_losses: [cross_entropy, binary_cross_entropy]
  head_loss_weights: [1.0, 2.0]
```

**Sweeping hyperparameters** reuses the same `Run` object — every `finetune()` call writes to its own automatically-numbered subdirectory under `output_dir` (`run_0001`, `run_0002`, ...), so nothing overwrites a previous run, even across separate script invocations:

```python
results = []
for lr in [5e-4, 1e-4, 5e-5]:
    opt.update_params(lr=lr)
    results.append(opt.finetune())  # dict of every hyperparameter used, incl. dataset + output_dir

# results: one row per run, directly usable as pandas.DataFrame(results)
```

### CLI (alternative)

There is exactly one CLI flag — everything else comes from the file:

```bash
python -m stromae.finetuning --config_path my_run.yaml
```

### Key field reference

**Heads** : all three fields are optional. Left out, every head in `heads` is trained, multiclass heads use `cross_entropy`, multilabel heads use `binary_cross_entropy`, and each loss is weighted by `head_weights`. When you set them, indices and losses must be in the same order as heads appear in your config:

| Field | Description |
|---|---|
| `head_idx` | Which head indices to train, e.g. `[0, 1]` (default: all heads) |
| `head_losses` | Loss per trained head: `cross_entropy` or `binary_cross_entropy` |
| `head_loss_weights` | Float multiplier per trained head loss (default: from `head_weights`, else 1.0) |

For `multiclass` heads, always use `cross_entropy`.

For `multilabel` heads, both losses are supported. Pick based on how many labels are typically active at once:
- **`binary_cross_entropy`** (default choice): trains the multi-hot target directly, independent per-class decisions. Use this whenever several labels are commonly active together.
- **`cross_entropy`**: only appropriate when a multilabel head is usually near-single-label (0-1 active labels, occasionally 2). The multi-hot target is normalised into a soft distribution before being passed to CE (2 active labels become `[0.5, 0.5]`), which only makes sense if labels are competing for a single "slot" rather than routinely co-occurring. If your head regularly has many labels active at once, use `binary_cross_entropy` instead.

**Common training knobs:**

| Field | Recommended starting value |
|---|---|
| `lr` | `5e-4` |
| `min_lr` | `5e-6` |
| `layer_decay` | `0.75` (decays LR for earlier ViT layers) |
| `weight_decay` | `0.05` |
| `warmup_epochs` | 5–10 % of total epochs |
| `clip_grad` | `1.0` |
| `drop_path` | `0.1` |
| `color_jitter` | `0.4` for RGB video; `0.0` if segmaps are present |
| `aa` | `rand-m7-n4-mstd0.5-inc1` for standard training; `none` to disable |
| `smoothing` | `0.1` for multiclass; `0.0` for multilabel |

---

## Step 4 : Extract encoder features (optional)

Once you have a trained checkpoint, you can run the encoder on your dataset and save the representations to disk. These features can then be used in downstream tools such as [DLC2Action](https://github.com/AlexEMG/DLC2Action) without re-running the full model. Add to your `training:` section:

```yaml
training:
  resume: /path/to/best_checkpoint.pth
  extract_features: true
  features_output: /path/to/features
  output_dir: /path/to/output
```

```bash
python -m stromae.finetuning --config_path my_run.yaml
```

**What it does**: for each clip, `forward_features()` embeds all modalities, runs them through the 12 transformer blocks, and mean-pools the result to a single 768-dim vector. No classification head is applied.

**Output format**: one `.npy` file per animal track or session, saved under `features_output/<split>/`. The filename is derived from `dirname(video_path)`, for MammAlps this is the track ID (for example `S1_C2_E131_V0298_ID1_T1.npy`), for ESK it is the session directory. Each file has shape `(n_clips, 768)` with clips sorted by `start_s`.

**Requirements**: `resume` must point to a fine-tuned checkpoint, not the pretrained backbone. The pretrained backbone only initialises the transformer weights, the modality embedders are randomly initialised and only become meaningful after training.

---

## Bonus step : If you want to add a new modality type

If your data has a modality type not currently supported (for example depth maps, IMU), you need three additions.

### 1. Register the modality type

In [stromae/modality/modality_registry.py](stromae/modality/modality_registry.py), register it with its modality type so the rest of the system can identify it:

```python
from .base_modality import VideoModality  # or write your own BaseModality subclass

register_modality('depth', VideoModality, ModalityConfig(
    name='depth',
    modality_type='video',   # use an existing type if the embedding is the same
    description='Depth map frames',
))
```

If the embedding architecture differs from all existing types, create a new `BaseModality` subclass in `base_modality.py` and give it a new `modality_type` string (per example `'depth'`). Then add a corresponding branch in the `modeling_finetune.py` initialization loop where embedders are built, the loop already dispatches on `get_modality_type(mod_name)`.

### 2. Add loading logic in `generic_dataset.py`

The loading dispatch in `__getitem__` already uses `get_modality_type`. If your new modality maps to an existing type (per example `'video'`), loading is handled automatically. If it needs custom loading, add a branch:

```python
elif mod_type == 'depth':
    inputs[mod_name] = self._load_depth(row, frame_ids)
```

Implement `_load_depth` following the pattern of `_load_video`. If it needs a dedicated root path field, add it to `DatasetConfig` (`stromae/config/dataset_configs.py`) alongside the existing `video_path`/`audio_path`/... fields.

### 3. Declare it in your config

```yaml
training:
  modalities: [video, depth]
  modality_params:
    depth:
      input_size: 224
```

---

## Checklist

- [ ] CSV has `video_path`, timing columns (`start_s`/`end_s` or `start_frame`/`end_frame`), and one column per head
- [ ] Head names match CSV column names, or `csv_column` is set where they differ
- [ ] `dataset:` has `video_path`/`anno_path` (and any other modality paths you use) set
- [ ] `head_idx`, `head_losses`, `head_loss_weights` have the same number of entries as your active heads, in config order
- [ ] Use `cross_entropy` for `multiclass` heads and `binary_cross_entropy` for `multilabel` heads
- [ ] Overfitting sanity check passes before launching a full run
- [ ] `color_jitter: 0`, `aa: none` if your run includes segmaps
- [ ] For a sweep, `output_dir` is set once — `finetune()` derives a fresh numbered subdirectory per call automatically
