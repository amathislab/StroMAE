# Dataset Preparation Reference

This document covers everything related to structuring your data for `stromae`: CSV format, accepted column names, label encoding, and file layout for each modality type.

For the full training tutorial (config files, launch commands, adding new modalities) see [TUTORIAL.md](TUTORIAL.md).

---

## CSV format

Create a folder that will be your dataset's `anno_path` (the `anno_path` key on the `dataset:` section of your run config). Inside it you need `train.csv` and, optionally, `val.csv` and `test.csv`. All present files must have the same columns.

### Minimum required columns

```
video_path,start_s,end_s,<your_label_column>
```

- **`video_path`** : path to the video *relative to the dataset's `video_path`* (set on the `dataset:` section of your run config). For standard clips this is `subdir/clip_name.mp4`. For ESK-style chunk directories it is `subject/session/video_clips/hololens.mp4` (the `.mp4` suffix is handled internally).
- **`start_s`** / **`end_s`** : clip boundaries in seconds (floats).
  **Alternative:** use `start_frame` / `end_frame` (integer frame indices) instead. For the plain single-file `video` layout this bypasses FPS multiplication entirely, which is more robust for variable-FPS recordings. It does **not** remove the FPS dependency for ESK-style chunk directories (chunk selection assumes a nominal 30 fps to pick the right 30-second file) or for `pose` (chunk timing is hardcoded to 30 fps) — both still need real-world timing to line up with that value.
- **Your label column(s)** : one column per head. The column name must match the head name in your config, unless you set `csv_column` in the head config.

### Accepted column name aliases

| Canonical | Accepted aliases |
|---|---|
| `video_path` | `vid_path` |
| `start_s` | `start_timestamp`, `Start` |
| `end_s` | `end_timestamp`, `End` |

### Label formats

**Single-label (multiclass)** : one string value per row:
```
video_path,start_s,end_s,verb
subject/session/video_clips/hololens.mp4,10.0,14.0,cut
subject/session/video_clips/hololens.mp4,20.0,24.0,pour
```

**Multi-label (multilabel)** : comma- or semicolon-separated values in the cell:
```
video_path,start_s,end_s,action
clips/clip001.mp4,0.0,5.0,run;jump
clips/clip002.mp4,0.0,5.0,eat
```

Label mappings (string → integer) are generated automatically by scanning all available splits. You never need to write a label map by hand.

### Extra columns for specific modalities

| Case | Extra columns needed |
|---|---|
| A `video` instance using `path_mode: index` (e.g. a pre-extracted hand crop — see [TUTORIAL.md](TUTORIAL.md)) | `index` : integer, used to find the file |
| `audio` (timestamp mode) | `start_s` / `end_s` are used to slice a session-level WAV |

---

## Path resolution for non-video modalities

The framework supports two modes for locating pose, audio, and segmap files, controlled by `path_inference` in your config.

### Option 1 : Explicit paths (default, zero ambiguity)

Each modality that appears in your config must have a dedicated path column in the CSV. The dataset's own root fields (`video_path`, `pose_path`, etc. — set on the `dataset:` section of your run config) are used as optional prefixes when paths are relative.

```
video_path,              pose_path,           audio_path,       start_s, end_s, verb
clips/holo.mp4,          pose/subject01/,     audio/holo.wav,   0.0,     5.0,   cut
```

No `path_inference` field needed in the config. This is the recommended approach for new datasets since it is unambiguous regardless of how you organise your files on disk.

### Option 2 : Inferred paths (`path_inference`)

The CSV only contains `video_path`. Set `path_inference` in your config and the loader derives all other modality paths from it.

```yaml
path_inference: dirname          # use dirname(video_path) as the root for all modalities
# or
path_inference: subject_session  # use the first two path segments of video_path as the shared root
```

| `path_inference` | `video_path` example | Pose looked up at |
|---|---|---|
| `dirname` | `subject01/session01/clip.mp4` | `{pose_path}/subject01/session01/body_pose/` |
| `subject_session` | `subject01/session01/video_clips/holo.mp4` | `{pose_path}/subject01/session01/body_pose/` |

Use `dirname` when all modality files live alongside the video.
Use `subject_session` for ESK-style datasets where video files are one level deeper than the other modalities.

### Resolution order

For every non-video modality the loader checks in this order:
1. Explicit CSV column (`pose_path`, `audio_path`, `segmap_path`, `features_path`) → use it directly
2. `path_inference` set in config → derive from `video_path`
3. Neither → for `pose`, `audio`, and `segmap`, log a warning and skip that modality for the sample. For `features`, this is fatal instead — it raises `ValueError`/`FileNotFoundError` rather than degrading gracefully, since a missing pre-extracted feature vector usually means a real data problem worth stopping on rather than silently zero-filling.

---

## File layout per modality

### `video` : single-file clips

```
{video_path}/
└── subdir/clip_name.mp4          # video_path in CSV: "subdir/clip_name.mp4"
```

The `.mp4` extension in the CSV is optional, the loader handles both forms.

### `video` : ESK-style 30-second chunk directories

```
{video_path}/
└── subject01/session01/video_clips/
    └── hololens.mp4/             # a directory, not a file
        ├── 0.mp4
        ├── 30.mp4
        └── 60.mp4
```

`video_path` in the CSV: `subject01/session01/video_clips/hololens.mp4`. The loader detects that the path resolves to a directory and picks the right 30-second chunk from `start_s` automatically.

### `audio`

```
{audio_path}/
└── subdir/clip_name.wav          # mirrors video_path with .mp4 → .wav
```

The WAV path is `{audio_path}/{video_path_without_extension}.wav` by default. If your CSV has an explicit `audio_path` column and its value ends in `.wav`, that exact path is used as the complete file instead, one row, one file. This is needed when several clips share the same source video (e.g. MammAlps-S2, where multiple clips are cut from one longer session recording): the default one-file-per-video convention would have every clip from that video collide on the same WAV filename.

Two modes (set `audio_mode` in your config):

- **`clip`** (default) : one pre-cut WAV per clip, loaded in full.
- **`timestamp`** : one session-level WAV; `start_s`/`end_s` from the CSV slice the segment.

### `segmap`

```
{segmap_path}/
├── subdir/clip_name.mp4          # RGB segmap video (MammAlps SNP format)
├── subdir/clip_name.npz          # flat array format
└── folder_name/
    └── clip_name.npz             # nested array format
```

The loader tries in order: `{segmap_path}/{video_path}.mp4` → nested `.npz` → flat `.npz`/`.npy`. If none is found it returns zeros and logs a warning.

### `pose` : 3D skeleton

Pose chunk files are looked up under `{pose_root}/pose_3d[_wconf_all]/{component}/`, where `pose_root` is resolved by the path resolution mode described above. Each chunk is 100 seconds of data (3000 frames at 30 fps), named by index (`0.npy`, `1.npy`, …).

```
{pose_path}/
└── <resolved root>/
    ├── pose_3d_wconf_all/        # when pose_type: wconf (5 dims, includes confidence)
    │   ├── body_pose/
    │   │   ├── 0.npy
    │   │   └── 1.npy
    │   └── hand_pose/
    │       └── 0.npy
    └── pose_3d/                  # when pose_type: original (3 dims)
        └── body_pose/
            └── 0.npy
```

Control which components to load with `pose_components: [body]`, `[hand]`, or `[body, hand]` in the config.

**Examples using `path_inference: subject_session`:**

| `video_path` in CSV | Pose looked up at |
|---|---|
| `subject01/session01/video_clips/holo.mp4` | `{pose_path}/subject01/session01/pose_3d/body_pose/` |
| `P02/S03/clips/cam.mp4` | `{pose_path}/P02/S03/pose_3d/body_pose/` |
