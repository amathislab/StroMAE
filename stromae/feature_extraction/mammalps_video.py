"""
extract_mammalps_features.py

This script extracts StroMAE features from Mammalps dataset videos with tracking data.
Features are extracted per tracked individual across frames from JSON detection files  
similar to the DINO feature extraction approach.

Usage:
    python -m stromae.feature_extraction.mammalps_video \
        --data_path /path/to/dense_annotations \
        --video_path /path/to/raw_videos \
        --output_dir /path/to/save/features \
        --ckpt_path /path/to/checkpoint.pth \
        --model vit_large_patch16_224 \
        --num_frames 16

Or programmatically via ``stromae.extract_features(configs, dataset="mammalps", modality="video")``.
"""

import argparse
import json
import os
import random
from collections import defaultdict
from functools import partial

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# Import StroMAE VisionTransformer directly
from stromae.model.modeling_finetune import VisionTransformer


def get_frame_crops_transform(input_size=224):
    """Get transform for frame crops."""
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def load_model(args, device):
    """Load the StroMAE model from checkpoint."""
    # Create model directly using VisionTransformer class
    if args.model == 'vit_base_patch16_224':
        model = VisionTransformer(
            img_size=args.input_size,
            patch_size=16,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            num_classes=args.nb_classes,
            all_frames=args.num_frames,
            tubelet_size=args.tubelet_size,
            drop_rate=0.0,
            drop_path_rate=args.drop_path_rate,
            attn_drop_rate=0.0,
            head_drop_rate=0.0,
            use_mean_pooling=args.use_mean_pooling,
            init_scale=0.001,
            with_cp=False,
            token_type='video'
        )
    elif args.model == 'vit_large_patch16_224':
        model = VisionTransformer(
            img_size=args.input_size,
            patch_size=16,
            embed_dim=1024,
            depth=24,
            num_heads=16,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            num_classes=args.nb_classes,
            all_frames=args.num_frames,
            tubelet_size=args.tubelet_size,
            drop_rate=0.0,
            drop_path_rate=args.drop_path_rate,
            attn_drop_rate=0.0,
            head_drop_rate=0.0,
            use_mean_pooling=args.use_mean_pooling,
            init_scale=0.001,
            with_cp=False,
            token_type='video'
        )
    elif args.model == 'vit_huge_patch16_224':
        model = VisionTransformer(
            img_size=args.input_size,
            patch_size=16,
            embed_dim=1280,
            depth=32,
            num_heads=16,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            num_classes=args.nb_classes,
            all_frames=args.num_frames,
            tubelet_size=args.tubelet_size,
            drop_rate=0.0,
            drop_path_rate=args.drop_path_rate,
            attn_drop_rate=0.0,
            head_drop_rate=0.0,
            use_mean_pooling=args.use_mean_pooling,
            init_scale=0.001,
            with_cp=False,
            token_type='video'
        )
    else:
        raise ValueError(f"Unsupported model: {args.model}")
    
    if args.ckpt_path:
        print(f"Loading checkpoint from: {args.ckpt_path}")
        checkpoint = torch.load(args.ckpt_path, map_location='cpu')
        
        checkpoint_model = None
        for key in ['model', 'module', 'state_dict']:
            if key in checkpoint:
                checkpoint_model = checkpoint[key]
                break
        if checkpoint_model is None:
            checkpoint_model = checkpoint
        
        # Mapping checkpoint keys to model keys
        new_checkpoint_model = {}
        for k, v in checkpoint_model.items():
            k = k.replace('module.', '')
            k = k.replace('backbone.', '')
            # Skip head keys as we only need the backbone for feature extraction
            if 'head' in k or 'cls' in k:
                continue
            new_checkpoint_model[k] = v
                
        msg = model.load_state_dict(new_checkpoint_model, strict=False)
        print(f"Loaded checkpoint with message: {msg}")
    
    
    model.to(device)
    model.eval()
    return model


def get_json_paths(data_path):
    """Get all JSON tracking files from the data directory."""
    jsons = []
    for scene in os.listdir(data_path):
        scene_path = os.path.join(data_path, scene)
        if not os.path.isdir(scene_path):
            continue
        for camera in os.listdir(scene_path):
            camera_path = os.path.join(scene_path, camera)
            if not os.path.isdir(camera_path):
                continue
            for file in os.listdir(camera_path):
                if file.endswith(".json"):
                    jsons.append(os.path.join(scene, camera, file))
    return jsons


def get_video_path(video_folder, json_path):
    """Get video path corresponding to JSON file."""
    camera = os.path.basename(os.path.dirname(json_path))
    scene = os.path.basename(os.path.dirname(os.path.dirname(json_path)))
    video_name = os.path.splitext(os.path.basename(json_path))[0] + ".mp4"
    video_path = os.path.join(video_folder, scene, camera, video_name)
    return video_path


def extract_features_from_json(
    json_file,
    video_path,
    output_dir,
    model,
    device,
    transform,
    num_frames=16,
):
    """
    Extract StroMAE features from a single video using tracking JSON.
    
    Args:
        json_file: Path to JSON tracking file
        video_path: Path to video file
        output_dir: Directory to save features
        model: StroMAE model
        device: Torch device
        transform: Image transform
        num_frames: Number of frames per clip for StroMAE
    """
    # Parse JSON
    with open(json_file, "r") as f:
        content = json.load(f)

    # Skip automatically discarded files
    info = content.get("info", {})
    if info.get("automatically_discarded", False):
        return

    frames_data = content.get("frames", [])
    if not frames_data:
        print(f"No frames in {json_file}")
        return

    video_name = os.path.splitext(os.path.basename(video_path))[0]

    # Parse tracking: track_id -> frame_idx -> bbox
    tracking = defaultdict(dict)
    min_frames = {}
    max_frames = {}
    
    for frame in frames_data:
        frame_idx = frame["frame_id"]
        detections = frame.get("detections", [])
        for det in detections:
            track_id = str(det["track_id"])
            bbox = det["bbox"]
            tracking[track_id][frame_idx] = bbox
            
            if track_id not in min_frames:
                min_frames[track_id] = frame_idx
                max_frames[track_id] = frame_idx
            else:
                min_frames[track_id] = min(min_frames[track_id], frame_idx)
                max_frames[track_id] = max(max_frames[track_id], frame_idx)

    if not tracking:
        # Silently skip files with no tracking data
        return

    cap = cv2.VideoCapture(video_path)
    
    # Store per-frame crops: track_id -> [(frame_idx, crop_tensor), ...]
    track_frames = defaultdict(list)
    
    # Map frame_idx -> [track_ids]
    frame_map = defaultdict(list)
    for tid, frames_dict in tracking.items():
        for fidx in frames_dict.keys():
            frame_map[fidx].append(tid)

    sorted_frames = sorted(frame_map.keys())
    
    if not sorted_frames:
        print("No tracking data found.")
        cap.release()
        return

    cap_idx = -1
    
    # Extract crops from video
    for target_frame in tqdm(sorted_frames, desc=f"Extracting crops from {video_name}", leave=False):
        if target_frame > cap_idx + 100:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            cap_idx = target_frame - 1
            
        while cap_idx < target_frame:
            ret, frame = cap.read()
            cap_idx += 1
            if not ret:
                break
        
        if not ret:
            break
            
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        
        tracks = frame_map[target_frame]
        for tid in tracks:
            bbox = tracking[tid][target_frame]
            crop = pil_img.crop(bbox)
            crop_tensor = transform(crop)
            track_frames[tid].append((target_frame, crop_tensor))

    cap.release()

    # Process each track with StroMAE
    features_dict = {}
    
    for tid in tqdm(track_frames.keys(), desc=f"StroMAE features: {video_name}", leave=False):
        sorted_clips = sorted(track_frames[tid], key=lambda x: x[0])
        frame_indices = [x[0] for x in sorted_clips]
        frame_tensors = [x[1] for x in sorted_clips]
        
        # Need at least num_frames
        if len(frame_tensors) < num_frames:
            while len(frame_tensors) < num_frames:
                frame_tensors.append(frame_tensors[-1] if frame_tensors else torch.zeros(3, 224, 224))
                frame_indices.append(frame_indices[-1] if frame_indices else 0)
        
        # Extract features with sliding window
        track_features = []
        stride = max(1, num_frames // 2)
        
        for start_idx in range(0, len(frame_tensors), stride):
            end_idx = min(start_idx + num_frames, len(frame_tensors))
            
            if end_idx - start_idx < num_frames:
                start_idx = max(0, len(frame_tensors) - num_frames)
                end_idx = len(frame_tensors)
            
            clip_tensors = frame_tensors[start_idx:end_idx]
            clip_frame_ids = frame_indices[start_idx:end_idx]
            
            while len(clip_tensors) < num_frames:
                clip_tensors.append(clip_tensors[-1])
                clip_frame_ids.append(clip_frame_ids[-1])
            
            # Stack: (T, C, H, W) -> (C, T, H, W)
            clip_tensor = torch.stack(clip_tensors[:num_frames])
            clip_tensor = clip_tensor.permute(1, 0, 2, 3).unsqueeze(0)  # (1, C, T, H, W)
            clip_tensor = clip_tensor.to(device)
            
            with torch.no_grad():
                inputs = (clip_tensor,None, None)
                features = model.forward_features(inputs)
                features = features.cpu().numpy()[0]
            
            mid_frame = clip_frame_ids[len(clip_frame_ids) // 2]
            track_features.append((mid_frame, features))
            
            if end_idx >= len(frame_tensors):
                break
        
        # Create dense feature array
        start_f = min_frames[tid]
        end_f = max_frames[tid]
        span = end_f - start_f + 1
        
        if not track_features:
            continue
        
        dim = track_features[0][1].shape[0]
        dense_feats = np.zeros((span, dim), dtype=np.float32)
        
        feature_frame_indices = [f[0] for f in track_features]
        feature_vectors = [f[1] for f in track_features]
        
        # Fill with nearest neighbor interpolation
        for i in range(span):
            actual_frame = start_f + i
            nearest_idx = min(range(len(feature_frame_indices)), 
                            key=lambda x: abs(feature_frame_indices[x] - actual_frame))
            dense_feats[i] = feature_vectors[nearest_idx]
        
        features_dict[tid] = dense_feats

    # Save features
    os.makedirs(output_dir, exist_ok=True)
    
    for clip_id, feats in features_dict.items():
        key_name = f"{video_name}_{clip_id}"
        file_name = f"{key_name}_videomae.npy"
        out_file = os.path.join(output_dir, file_name)
        
        data = {key_name: feats}
        np.save(out_file, data)


def main(args):
    """Main extraction function."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = load_model(args, device)
    print(f"Model loaded successfully")
    
    transform = get_frame_crops_transform(args.input_size)
    
    print(f"Scanning for JSON files in: {args.data_path}")
    jsons = get_json_paths(args.data_path)
    print(f"Found {len(jsons)} JSON files")
    
    if len(jsons) == 0:
        print("No JSON files found. Check data_path.")
        return
    
    for j in tqdm(jsons, desc="Processing videos"):
        json_path = os.path.join(args.data_path, j)
        video_path = get_video_path(args.video_path, j)
        
        if not os.path.exists(video_path):
            print(f"Warning: Video not found: {video_path}")
            continue
        
        extract_features_from_json(
            json_path,
            video_path,
            args.output_dir,
            model,
            device,
            transform,
            num_frames=args.num_frames,
        )
    
    print(f"\nFeature extraction complete!")
    print(f"Features saved to: {args.output_dir}")


def build_parser():
    """Build the argument parser (shared by CLI use and programmatic overrides)."""
    parser = argparse.ArgumentParser(
        'Extract StroMAE features from Mammalps dataset',
        add_help=True
    )

    parser.add_argument('--data_path', type=str, required=False, default=None,
                        help='Path to dense_annotations directory with JSON tracking files (required)')
    parser.add_argument('--video_path', type=str, required=False, default=None,
                        help='Path to raw_videos directory (required)')
    parser.add_argument('--output_dir', type=str, required=False, default=None,
                        help='Directory to save extracted features (required)')

    parser.add_argument('--ckpt_path', type=str, default=None,
                        help='Path to StroMAE checkpoint (optional)')
    parser.add_argument('--model', default='vit_large_patch16_224', type=str,
                        help='Model architecture')
    parser.add_argument('--nb_classes', default=[31, 78], nargs='+', type=int,
                        help='Number of classes for each head')
    parser.add_argument('--input_size', default=224, type=int,
                        help='Input size for the model')
    parser.add_argument('--tubelet_size', type=int, default=2,
                        help='Tubelet size for video patches')
    parser.add_argument('--drop_path_rate', type=float, default=0.2,
                        help='Drop path rate')
    parser.add_argument('--use_mean_pooling', action='store_true', default=True,
                        help='Use mean pooling instead of cls token')

    parser.add_argument('--num_frames', default=16, type=int,
                        help='Number of frames per clip for StroMAE')
    parser.add_argument('--seed', default=0, type=int,
                        help='Random seed for reproducibility')

    return parser


def get_args():
    """Parse command line arguments."""
    return build_parser().parse_args()


if __name__ == '__main__':
    args = get_args()
    main(args)
