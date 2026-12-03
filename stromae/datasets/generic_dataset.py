"""
generic_dataset.py

A unified, data-driven PyTorch Dataset for multimodal tasks.
It dynamically loads modalities (video, audio, pose, etc.) and constructs
target dictionaries based strictly on a DatasetConfig.
This design allows us to easily adapt to new datasets (like MammAlps and SmartKitchen)
If you want to add a new dataset, keep in mind these loading functions are adapted to
MammAlps and SmartKitchen formats. For a new dataset, you would have to implement your loading functions in this file.
"""

import os
import csv
import re
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from .video_reader import video_loader, esk_pose_reader, segmap_array_loader, segmap_video_loader, get_frame_ids


def resolve_modality_root(row, modality_type, cli_root, path_inference=None):
    """
    Resolve the base directory for a non-video modality.

    Priority:
    1. Explicit CSV column '{modality_type}_path' — zero ambiguity, always wins.
    2. path_inference declared in config — derive from video_path:
       - 'dirname'         : dirname(video_path), works when all modalities are co-located.
       - 'subject_session' : first two path segments, for ESK-style sibling directories.
    3. Neither set — returns None (caller should warn and skip or raise).
    """
    explicit = row.get(f'{modality_type}_path', '').strip()
    if explicit:
        return os.path.join(cli_root, explicit) if cli_root else explicit

    if path_inference is not None:
        video_path = row.get('video_path', row.get('vid_path', '')).replace('\\', '/')
        if path_inference == 'dirname':
            base = os.path.dirname(video_path)
        elif path_inference == 'subject_session':
            parts = video_path.split('/')
            base = '/'.join(parts[:2]) if len(parts) >= 2 else ''
        else:
            raise ValueError(
                f"Unknown path_inference '{path_inference}'. "
                f"Use 'dirname' or 'subject_session'."
            )
        if cli_root and base:
            return os.path.join(cli_root, base)
        return cli_root or base or ''

    return None


def collate_fn_video_audio_segmap(batch):
    """
    Custom collate function for multimodal data dictionaries.
    
    Handles items returned by __getitem__ in the format:
    (inputs_dict, targets_dict, idx)
    
    Args:
        batch: List of tuples from dataset __getitem__
        
    Returns:
        inputs_collated (dict): Batched input modalities ready for model()
        targets_collated (dict): Batched targets ready for loss calculation
        indices_batch (tensor): Batched sample indices
    """
    inputs_list = []
    targets_list = []
    indices = []
    
    for item in batch:
        inputs, targets, idx = item
        inputs_list.append(inputs)
        targets_list.append(targets)
        indices.append(idx)
        
    inputs_collated = {}
    input_keys = set().union(*(d.keys() for d in inputs_list))
    
    batch_size = len(inputs_list)
    for key in input_keys:
        tensors = [d[key] for d in inputs_list if key in d and d[key] is not None]
        if len(tensors) > 0:
            if len(tensors) != batch_size:
                raise RuntimeError(
                    f"Collate mismatch for key '{key}': got {len(tensors)} tensors "
                    f"but batch_size={batch_size}. Some samples returned None for this modality."
                )
            inputs_collated[key] = torch.stack(tensors, dim=0)

    targets_collated = {}
    target_keys = set().union(*(d.keys() for d in targets_list))
    
    for key in target_keys:
        tensors = [d[key] for d in targets_list if key in d and d[key] is not None]
        if len(tensors) > 0:
            targets_collated[key] = torch.stack(tensors, dim=0)
            
    indices_batch = torch.tensor(indices, dtype=torch.long)
    
    # batch_data, targets_list, sample_idx
    return inputs_collated, targets_collated, indices_batch


class FlexibleMultiModalDataset(Dataset):
    def __init__(
        self,
        dataset_config,
        training_config,
        anno_path,
        mode,
        label_mapping,
        heads_mapping,
        nb_classes,
        transform=None,
        **kwargs
    ):
        """
        Args:
            dataset_config: Where this dataset's files live and how to parse its CSV (DatasetConfig).
            training_config: Which modalities/heads this run trains on (TrainingConfig).
            anno_path: Path to the CSV file for this split (train/val/test).
            mode: 'train', 'validation', or 'test'.
            label_mapping: Dictionary mapping labels to IDs for each head.
            heads_mapping: Dictionary containing head IDs and their specific metrics.
            nb_classes: List of the number of classes per head.
            **kwargs: Additional arguments (video_path, audio_path, etc.)
        """
        super().__init__()
        self.dataset_config = dataset_config
        self.training_config = training_config
        self.mode = mode
        self.label_mapping = label_mapping
        self.heads_mapping = heads_mapping
        self.nb_classes = nb_classes
        self.transform = transform
        self.kwargs = kwargs
        
        self.video_path = kwargs.get('video_path', '')
        self.audio_path = kwargs.get('audio_path', '')
        self.segmap_path = kwargs.get('segmap_path', '')
        self.pose_path = kwargs.get('pose_path', '')
        self.features_path = kwargs.get('features_path', '')
        self.samples = self._load_annotations(anno_path)
        
        self.pos_class_weights = self._compute_class_weights()

    def _load_annotations(self, anno_path):
        """Reads the CSV and stores rows as a list of dictionaries."""
        samples = []
        delimiter = self.dataset_config.csv_delimiter
        
        with open(anno_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter=delimiter)
            for row in reader:
                samples.append(row)
                
        print(f"[{self.mode.upper()}] Loaded {len(samples)} samples from {anno_path}")
        if samples:
            vp = samples[0].get('video_path', samples[0].get('vid_path', '??'))
            t0 = samples[0].get('start_s', samples[0].get('start_timestamp', samples[0].get('Start', '?')))
            t1 = samples[0].get('end_s', samples[0].get('end_timestamp', samples[0].get('End', '?')))
            print(f"[{self.mode.upper()}] Row[0]: video_path='{vp}'  Start={t0}  End={t1}")
        return samples

    def _compute_class_weights(self):
        """
        Compute class weights based on class frequency in the dataset.
        Uses inverse frequency weighting to handle imbalanced classes.
        
        Returns:
            List of weight tensors, one for each head.
        """
        weights_list = []
        
        for head_name, mapping_info in self.heads_mapping.items():
            metric = mapping_info.get("metric", "multiclass")
            head_id = mapping_info.get("head_id", 0)
            csv_col = mapping_info.get("csv_column", head_name)
            num_classes = self.nb_classes[head_id]

            class_counts = np.zeros(num_classes, dtype=np.float64)

            # Count occurrences of each class in the dataset
            for sample in self.samples:
                raw_label = sample.get(csv_col, "").strip()
                
                if metric == "multiclass":
                    # Single label case
                    label_idx = self.label_mapping[head_name].get(raw_label, -1)
                    if label_idx != -1:
                        class_counts[label_idx] += 1
                        
                elif metric == "multilabel":
                    # Multiple labels case
                    items = re.split(r'[;,]', raw_label)
                    for item in items:
                        item = item.strip()
                        if item and item.lower() != 'none':
                            label_idx = self.label_mapping[head_name].get(item, -1)
                            if label_idx != -1:
                                class_counts[label_idx] += 1
            
            epsilon = 1e-6
            total_samples = len(self.samples)

            if total_samples > 0 and class_counts.sum() > 0:
                if metric == "multilabel":
                    # BCE pos_weight: (num_negative / num_positive) per class, clipped to [1, 20]
                    n_pos = class_counts + epsilon
                    n_neg = total_samples - class_counts + epsilon
                    class_weights = np.clip(n_neg / n_pos, 1.0, 20.0)
                else:
                    # CE class weight: inverse frequency normalised to mean=1
                    class_weights = total_samples / (num_classes * (class_counts + epsilon))
                    class_weights = class_weights / class_weights.mean()
            else:
                class_weights = np.ones(num_classes)
            
            weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
            weights_list.append(weight_tensor)
            
            print(f"[{self.mode.upper()}] Head '{head_name}' - Class counts: {class_counts}, "
                  f"Weights: {class_weights}")
        
        return weights_list

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        row = self.samples[idx]
        inputs = {}
        targets = {}

        # Audio, segmap and pose are all sampled on the frame grid produced by
        # the video branch, so video must run first. Sorting here (rather than
        # trusting the declaration order in `modalities`) means a config listing
        # e.g. [audio, video] still aligns correctly instead of silently
        # falling back to an unaligned clip.
        instances = sorted(self.training_config.get_modality_instances(),
                           key=lambda mi: mi[1] != 'video')

        # With no video branch at all (audio-only, segmap-only, segmap+audio,
        # ...) the frame grid is derived from the CSV bounds instead, so those
        # modalities stay usable on their own.
        has_video = any(mod_type == 'video' for _, mod_type in instances)
        frame_ids = [] if has_video else self._derive_frame_ids(row)

        for mod_name, mod_type in instances:
            if mod_type == 'video':
                inputs[mod_name], frame_ids = self._load_video(row, mod_name)
            elif mod_type == 'audio':
                inputs[mod_name] = self._load_audio(row, frame_ids)
            elif mod_type == 'segmap':
                inputs[mod_name] = self._load_segmap(row, frame_ids)
            elif mod_type == 'pose':
                inputs[mod_name] = self._load_pose(row, frame_ids)
            elif mod_type == 'features':
                inputs[mod_name] = self._load_features(row)

        if self.transform:
            for mod in list(inputs):
                mod_type = self.training_config.get_modality_type(mod)
                if mod_type not in ('video', 'segmap') or inputs[mod] is None:
                    continue
                if isinstance(inputs[mod], np.ndarray):
                    if mod_type == 'video':
                        frames = [Image.fromarray(f).convert('RGB') for f in inputs[mod]]
                    else:
                        frames = [Image.fromarray(f) for f in inputs[mod]]
                    transformed_frames = self.transform(frames)
                    if isinstance(transformed_frames, list):
                        inputs[mod] = torch.stack(transformed_frames, dim=0)
                    else:
                        inputs[mod] = transformed_frames

        for mod in list(inputs):
            if self.training_config.get_modality_type(mod) in ('video', 'segmap') and isinstance(inputs[mod], torch.Tensor):
                if inputs[mod].dim() == 4 and inputs[mod].shape[1] in (3, 1):
                    inputs[mod] = inputs[mod].permute(1, 0, 2, 3)
        

        for head_name, mapping_info in self.heads_mapping.items():
            metric = mapping_info.get("metric", "multiclass")
            csv_col = mapping_info.get("csv_column", head_name)
            raw_label = str(row.get(csv_col, ""))
            
            if metric == "multiclass":
                label_idx = self.label_mapping[head_name].get(raw_label.strip(), -1)
                targets[head_name] = torch.tensor(label_idx, dtype=torch.long)
                
            elif metric == "multilabel":
                num_classes = len(self.label_mapping[head_name])
                target_tensor = torch.zeros(num_classes, dtype=torch.float32)
                import re
                items = re.split(r'[;,]', raw_label)
                for item in items:
                    item = item.strip()
                    if item and item.lower() != 'none':
                        label_idx = self.label_mapping[head_name].get(item, -1)
                        if label_idx != -1:
                            target_tensor[label_idx] = 1.0
                targets[head_name] = target_tensor
                
        inputs = {k: v for k, v in inputs.items() if v is not None}
        targets = {k: v for k, v in targets.items() if v is not None}

        return inputs, targets, idx

    def _derive_frame_ids(self, row):
        """Frame grid for a clip that has no video branch.

        Audio, segmap and pose are normally sampled on the frame indices
        returned by ``_load_video``. When video is not among the configured
        modalities there is nothing to return them, so they are recomputed here
        from the CSV bounds using the same ``get_frame_ids`` schedule, which
        keeps a segmap-only or audio+segmap run on exactly the grid it would
        have had alongside video.

        Bounds resolution mirrors ``_load_video``: explicit frame indices when
        the CSV provides them, otherwise seconds scaled by ``fps``. Note that
        the indices are absolute within the source recording, matching what
        ``video_loader`` returns, since ``_load_audio`` makes them clip-relative
        itself.
        """
        num_frames = self.training_config.num_frames
        jitter     = (self.mode == 'train')

        if row.get('start_frame') is not None and row.get('end_frame') is not None:
            start_frame = int(float(row['start_frame']))
            end_frame   = int(float(row['end_frame']))
        else:
            fps     = float(self.kwargs.get('fps', 30.0))
            start_s = float(row.get('start_s', row.get('start_timestamp', row.get('Start', 0.0))))
            end_s   = float(row.get('end_s',   row.get('end_timestamp',   row.get('End',   10.0))))
            if start_s > 10000:  # millisecond timestamps (SmartKitchen quirk)
                start_s /= 1000.0
                end_s   /= 1000.0
            start_frame = int(round(start_s * fps))
            end_frame   = int(round(end_s * fps))

        # Same random-window behaviour video_loader applies for long clips.
        chunk_len = self.kwargs.get('chunk_len', 150)
        if chunk_len != -1 and (end_frame - start_frame) > chunk_len:
            start_frame = int(np.random.randint(start_frame, end_frame - chunk_len + 1))
            end_frame   = start_frame + chunk_len

        if end_frame <= start_frame:
            end_frame = start_frame + 1

        return get_frame_ids(start_frame, end_frame, num_frames=num_frames, jitter=jitter)

    def _load_video(self, row, mod_name):
        """Loads video frames. Loading behaviour is driven by modality_params in the training config."""
        params = self.training_config.get_instance_params(mod_name, 'video')

        vid_path = row.get('video_path', row.get('vid_path', ''))
        vid_path = os.path.splitext(vid_path)[0]

        num_frames = self.training_config.num_frames
        chunk_len  = self.kwargs.get('chunk_len', 150)
        jitter     = (self.mode == 'train')

        path_replace = params.get('path_replace')
        if path_replace:
            vid_path = vid_path.replace(path_replace[0], path_replace[1])

        root_kwarg = params.get('root_kwarg')
        root_path = self.kwargs.get(root_kwarg, self.video_path) if root_kwarg else self.video_path

        if params.get('path_mode') == 'index':
            vid_path = '{:0>8d}'.format(int(row.get('index', 0)))
            chunk_len = -1
            bounds = dict(start_frame=0, end_frame=100000)
        elif row.get('start_frame') is not None and row.get('end_frame') is not None:
            bounds = dict(start_frame=int(float(row['start_frame'])),
                          end_frame=int(float(row['end_frame'])))
        else:
            bounds = dict(
                start_second=float(row.get('start_s', row.get('start_timestamp', row.get('Start', 0.0)))),
                end_second=float(row.get('end_s',   row.get('end_timestamp',   row.get('End',   10.0)))),
                fps=float(self.kwargs.get('fps', 30.0)),
            )
        try:
            frames, frame_ids = video_loader(
                root=root_path,
                vid=vid_path,
                ext='mp4',
                chunk_len=chunk_len,
                num_frames=num_frames,
                threads=1,
                jitter=jitter,
                **bounds
            )
        except Exception as e:
            print(f"[video] Error loading {vid_path}: {e}")
            frame_ids = [0]*num_frames
            frames = np.zeros((num_frames, 384, 384, 3), dtype=np.uint8)

        spatial_crop = params.get('spatial_crop')
        if spatial_crop == 'left_half':
            frames = frames[:, :, :frames.shape[2] // 2]

        return frames, frame_ids

    def _load_audio(self, row, frame_ids):
        """
        Loads WAV → Kaldi mel filterbank. Two modes via config.audio_mode:
          "clip"      — WAV is pre-cut to match the clip; full file loaded.
          "timestamp" — WAV is session-level; start/end from CSV slice the segment.
        Output: (1, audio_length, melbins).
        """
        import torchaudio
        from stromae.transforms.audio_transforms import roll_mag_aug

        path_inference = self.dataset_config.path_inference
        audio_root = resolve_modality_root(row, 'audio', self.audio_path, path_inference)
        if not audio_root:
            if self.audio_path:
                print(
                    "[audio] WARNING: no 'audio_path' column in CSV and no 'path_inference' "
                    "set in config — skipping audio. Add an 'audio_path' column to your CSV "
                    "or set 'path_inference: dirname' in your DatasetConfig."
                )
            return None

        audio_mode = self.dataset_config.audio_mode
        # modality_params['audio'] overrides the flat TrainingConfig fallback — must match
        # the same precedence modeling_finetune.py uses to size the audio embedder, or the
        # loaded tensor shape silently diverges from what the model expects.
        audio_params = self.training_config.modality_params.get('audio', {})
        audio_length = audio_params.get('audio_length', self.kwargs.get('audio_length', 512))
        melbins      = audio_params.get('n_mels', audio_params.get(
            'melbins', self.kwargs.get('melbins', 128)))
        audio_mean   = self.kwargs.get('audio_mean', -12.897)
        audio_std    = self.kwargs.get('audio_std', 1.3489)
        fps          = float(self.kwargs.get('fps', 30.0))

        explicit_path = row.get('audio_path', '').strip()
        if explicit_path.lower().endswith('.wav'):
            wav_file = audio_root
        else:
            vid_stem = os.path.splitext(os.path.basename(row.get('video_path', row.get('vid_path', ''))))[0]
            wav_file = os.path.join(audio_root, f"{vid_stem}.wav")

        if not os.path.exists(wav_file):
            print(f"[audio] wav not found, using silence: {wav_file}")
            return torch.zeros(1, audio_length, melbins)

        try:
            if audio_mode == 'clip':
                waveform, sr = torchaudio.load(wav_file)
                # Derive clip duration from the waveform itself — more reliable than
                # trusting end_s from the CSV, and correct by definition for clip-matched audio.
                clip_video_frames = (waveform.shape[1] / sr) * fps
                relative_frame_ids = frame_ids

            else:  # timestamp mode
                start_s = float(row.get('start_s', row.get('start_timestamp', row.get('Start', 0.0))))
                end_s   = float(row.get('end_s',   row.get('end_timestamp',   row.get('End',   10.0))))
                if start_s > 10000:  # milliseconds → seconds
                    start_s /= 1000.0
                    end_s   /= 1000.0
                meta = torchaudio.info(wav_file)
                sr = meta.sample_rate
                frame_offset  = int(start_s * sr)
                num_wav_frames = int((end_s - start_s) * sr)
                waveform, sr = torchaudio.load(wav_file, frame_offset=frame_offset,
                                               num_frames=num_wav_frames)
                # Normalize frame_ids to be relative to clip start for alignment below
                clip_start_frame   = int(start_s * fps)
                relative_frame_ids = [f - clip_start_frame for f in frame_ids]
                clip_video_frames  = (end_s - start_s) * fps

        except Exception as e:
            print(f"[audio] Error loading {wav_file}: {e}")
            return torch.zeros(1, audio_length, melbins)

        waveform = waveform - waveform.mean()

        if self.mode == 'train':
            waveform = roll_mag_aug(waveform)

        if waveform.shape[1] < 442:
            return torch.zeros(1, audio_length, melbins)

        fbank = torchaudio.compliance.kaldi.fbank(
            waveform, htk_compat=True, sample_frequency=sr, use_energy=False,
            window_type='hanning', num_mel_bins=melbins, dither=0.0,
            frame_shift=10, frame_length=10
        )

        n_fbank = fbank.shape[0]
        if relative_frame_ids and clip_video_frames > 0:
            start_f = int(relative_frame_ids[0]  * n_fbank / clip_video_frames)
            end_f   = int(relative_frame_ids[-1] * n_fbank / clip_video_frames)
            fbank   = fbank[start_f:end_f]

        if fbank.shape[0] == 0:
            fbank = torch.zeros(audio_length, melbins)

        fbank = torch.nn.functional.interpolate(
            fbank.unsqueeze(0).unsqueeze(0),
            size=(audio_length, melbins),
            mode='bilinear', align_corners=False
        ).squeeze(0).squeeze(0)

        fbank = (fbank - audio_mean) / (audio_std * 2)

        if self.mode == 'train':
            fbank = self._aug_audio(fbank, melbins)

        return fbank.unsqueeze(0)  # (1, audio_length, melbins)

    def _aug_audio(self, fbank, melbins):
        """Apply frequency and time masking augmentation (SpecAugment)."""
        import torchaudio
        freqm = torchaudio.transforms.FrequencyMasking(48)
        timem = torchaudio.transforms.TimeMasking(192)
        fbank = fbank.transpose(0, 1).unsqueeze(0)  # (1, melbins, time)
        fbank = freqm(fbank)
        fbank = timem(fbank)
        fbank = fbank.squeeze(0).transpose(0, 1)     # (time, melbins)
        return fbank

    def _load_segmap(self, row, frame_ids):
        """
        Loads segmentation maps. Supports two formats:
        - .mp4 (MammAlps SNP): RGB video segmap, loaded with segmap_video_loader.
          Returns (T, H, W, 3) numpy array; transform + permute applied in __getitem__.
        - .npz / .npy: class-index segmap, loaded with segmap_array_loader.
          Returns float tensor (T, H, W) for one-hot encoding by SegMapEmbed1H.
        """
        path_inference = self.dataset_config.path_inference
        segmap_root = resolve_modality_root(row, 'segmap', self.segmap_path, path_inference)
        if not segmap_root:
            if self.segmap_path:
                print(
                    "[segmap] WARNING: no 'segmap_path' column in CSV and no 'path_inference' "
                    "set in config — skipping segmap. Add a 'segmap_path' column to your CSV "
                    "or set 'path_inference: dirname' in your DatasetConfig."
                )
            return torch.zeros((3, len(frame_ids), 224, 224), dtype=torch.float32)

        vid_path = os.path.splitext(row.get('video_path', row.get('vid_path', '')))[0]
        vid_name = os.path.basename(vid_path)
        base = os.path.join(segmap_root, vid_name)

        # Nested format: segmaps/{folder}/{vid_name}.npz where folder = vid_name with _cN stripped
        # e.g. S1_C1_E66_V0152_ID1_T1_c0 → segmaps/S1_C1_E66_V0152_ID1_T1/S1_C1_E66_V0152_ID1_T1_c0.npz
        _folder = re.sub(r'_c\d+$', '', vid_name)
        _nested = os.path.join(segmap_root, _folder, vid_name + '.npz')

        try:
            if os.path.exists(base + '.mp4'):
                # RGB video segmap (SNP format)
                frames = segmap_video_loader(
                    root=segmap_root,
                    vid=vid_name,
                    ext='mp4',
                    frame_ids=frame_ids,
                    threads=1
                )
                return frames  # (T, H, W, 3) numpy array
            elif os.path.exists(_nested):
                # Nested .npz format (MammAlps: folder/vid_name.npz)
                segmap = segmap_array_loader(filename=_nested, frame_ids=frame_ids, input_dim=224)
            else:
                # Flat .npz / .npy format (legacy)
                segmap_file = base + '.npz' if os.path.exists(base + '.npz') else base + '.npy'
                if not os.path.exists(segmap_file):
                    print(f"[segmap] WARNING: no segmap found for '{vid_name}' "
                          f"(tried nested={_nested}, flat={segmap_file}) — returning zeros")
                    return torch.zeros((3, len(frame_ids), 224, 224), dtype=torch.float32)
                segmap = segmap_array_loader(filename=segmap_file, frame_ids=frame_ids, input_dim=224)

            segmap_t = torch.from_numpy(segmap).long()
            # modality_params['segmap'] overrides the flat TrainingConfig fallback — same
            # precedence modeling_finetune.py uses to size the segmap embedder.
            segmap_params = self.training_config.modality_params.get('segmap', {})
            use_one_hot = segmap_params.get('segmap_one_hot', self.kwargs.get('segmap_one_hot', False))
            if use_one_hot:
                num_classes = segmap_params.get('segmap_chans', self.kwargs.get('num_classes_segmap', 10))
                one_hot = F.one_hot(segmap_t, num_classes=num_classes)  # (T, H, W, num_classes)
                return one_hot.permute(3, 0, 1, 2).float()  # (num_classes, T, H, W)
            return segmap_t.float()
        except Exception as e:
            print(f"[segmap] ERROR: failed to load '{vid_name}': {e} — returning zeros")
            return torch.zeros((3, len(frame_ids), 224, 224), dtype=torch.float32)

    def _load_pose(self, row, frame_ids):
        """
        Load pose data from chunk .npy files.

        Pose files are expected at:
            {pose_path}/{dirname(video_path)}/pose_3d_wconf_all/{component}/{chunk_id}.npy

        This mirrors the video_path structure — no subject/session naming is assumed.
        pose_components controls which parts to load: ['body'], ['body', 'hand'], etc.
        Body pose is center-normalized relative to mid-hip (joints 5-6).
        """
        path_inference = self.dataset_config.path_inference
        pose_root = resolve_modality_root(row, 'pose', self.pose_path, path_inference)
        if not pose_root:
            if self.pose_path:
                print(
                    "[pose] WARNING: no 'pose_path' column in CSV and no 'path_inference' "
                    "set in config — skipping pose. Add a 'pose_path' column to your CSV "
                    "or set 'path_inference: dirname' in your DatasetConfig."
                )
            return None

        pose_params   = self.training_config.modality_params.get('pose', {})
        pose_type     = pose_params.get('pose_type', 'wconf')
        components    = pose_params.get('pose_components', ['body'])
        clip_length   = len(frame_ids)
        if row.get('start_frame') is not None:
            _pose_fps = 30.0
            start_s = int(float(row['start_frame'])) / _pose_fps
            end_s   = int(float(row.get('end_frame', 0))) / _pose_fps
        else:
            start_s = float(row.get('start_s', row.get('start_second', 0.0)))
            end_s   = float(row.get('end_s',   row.get('end_second',   0.0)))
        jitter        = (self.mode == 'train')

        component_map = {'body': 'body_pose', 'hand': 'hand_pose'}
        all_poses = []
        for comp in components:
            if comp == 'eye':
                continue  # eye requires gaze computation; skip for now
            comp_dir = component_map.get(comp, comp)
            data = esk_pose_reader(
                pose_root, comp_dir,
                pose_type, start_s, end_s, clip_length, fps=30, jitter=jitter
            )
            all_poses.append(data)

        if not all_poses:
            return None

        poses = np.concatenate(all_poses, axis=1)  # (T, total_joints, dims)

        # Center body joints relative to mid-hip (SMPL joints 5-6)
        if 'body' in components:
            center = np.mean(poses[:, 5:7, :3], axis=1, keepdims=True)
            poses[:, :17, :3] -= center

        poses[np.isnan(poses)] = 0.0
        return torch.from_numpy(poses).float()

    def _load_features(self, row):
        """
        Load pre-extracted feature vectors from a .npy file.

        The file path is resolved as:
            {features_root}/{video_path_no_ext}.npy
        where features_root comes from the CSV 'features_path' column,
        or --features_path CLI arg, or path_inference.

        Expected shapes:
            (D,)   → single feature vector → reshaped to (1, D)
            (N, D) → N feature tokens      → passed as-is
        """
        path_inference = self.dataset_config.path_inference
        features_root = resolve_modality_root(row, 'features', self.features_path, path_inference)
        if not features_root:
            raise ValueError(
                "[features] No features_root resolved. Provide --features_path or a "
                "'features_path' column in your CSV."
            )

        video_path = row.get('video_path', row.get('vid_path', ''))
        feat_file = os.path.join(features_root, os.path.splitext(video_path)[0] + '.npy')

        if not os.path.exists(feat_file):
            raise FileNotFoundError(f"[features] Feature file not found: {feat_file}")

        data = np.load(feat_file).astype(np.float32)
        if data.ndim == 1:
            data = data[np.newaxis, :]  # (D,) → (1, D)
        return torch.from_numpy(data)