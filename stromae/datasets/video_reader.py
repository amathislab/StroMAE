"""
video_reader.py

This module provides utilities for reading and processing video data, including frame extraction, 
and segmentation map handling.

Based on Avion code base:
- https://github.com/zhaoyue-zephyrus/AVION
"""

import os.path as osp
import os
import numpy as np
import decord

def get_frame_ids(start_frame, end_frame, num_frames=32, jitter=True):
    frame_ids = np.convolve(np.linspace(start_frame, end_frame, num_frames + 1), [0.5, 0.5], mode='valid')
    if jitter:
        seg_size = float(end_frame - start_frame - 1) / num_frames
        shift = (np.random.rand(num_frames) - 0.5) * seg_size
        frame_ids += shift
    return frame_ids.astype(int).tolist()

def get_periodic_frame_ids(start_frame, end_frame, period, jitter=False):
    frame_ids = np.convolve(np.arange(start_frame, end_frame, period), [0.5, 0.5], mode='valid')
    if jitter:
        seg_size = float(end_frame - start_frame - 1) / period
        shift = (np.random.rand(period) - 0.5) * seg_size
        frame_ids += shift
    return frame_ids.astype(int).tolist()


def get_video_reader(videoname, num_threads, fast_rrc, rrc_params, fast_rcc, rcc_params):
    video_reader = None
    if fast_rrc:
        video_reader = decord.VideoReader(
            videoname,
            num_threads=num_threads,
            width=rrc_params[0], height=rrc_params[0],
            use_rrc=True, scale_min=rrc_params[1][0], scale_max=rrc_params[1][1],
        )
    elif fast_rcc:
        video_reader = decord.VideoReader(
            videoname,
            num_threads=num_threads,
            width=rcc_params[0], height=rcc_params[0],
            use_rcc=True,
        )
    else:
        video_reader = decord.VideoReader(videoname, num_threads=num_threads)
    return video_reader

# def video_loader(root, vid, ext, start_second, end_second,
#                  chunk_len=300, fps=30, num_frames=32,
#                  threads=1,
#                  fast_rrc=False, rrc_params=(224, (0.5, 1.0)),
#                  fast_rcc=False, rcc_params=(224, ),
#                  jitter=False):
#     assert fps > 0, 'fps should be greater than 0'
#     assert osp.exists(osp.join(root, '{}.{}'.format(vid, ext))), '{}.{} does not exist!'.format(vid, ext)

#     vr = get_video_reader(
#         osp.join(root, '{}.{}'.format(vid, ext)),
#         num_threads=threads,
#         fast_rrc=fast_rrc, rrc_params=rrc_params,
#         fast_rcc=fast_rcc, rcc_params=rcc_params,
#     )

#     end_second = min(end_second, len(vr) / fps)
#     total_duration_f = min((end_second - start_second) * fps, len(vr))

#     if chunk_len == -1 or total_duration_f <= chunk_len:
#         # We sample frames between provided start and end times
#         start_frame = int(np.round(start_second * fps))
#         end_frame = min(start_frame + total_duration_f, len(vr))
    
#     else:
#         # We select a random chunk within the provided timestamps
#         start_frame = np.random.randint(int(np.round(start_second * fps)), np.ceil(end_second * fps - chunk_len + 1))
#         end_frame = min(start_frame + chunk_len, len(vr))

#     frame_ids = get_frame_ids(start_frame, end_frame, num_frames=num_frames, jitter=jitter)

#     # load frames
#     assert max(frame_ids) < len(vr)
#     try:
#         frames = vr.get_batch(frame_ids).asnumpy()
#     except decord.DECORDError as error:
#         print(error)
#         frames = vr.get_batch([0] * len(frame_ids)).asnumpy()

#     # return torch.from_numpy(frames.astype(np.float32))
#     return frames, frame_ids

def video_loader(root, vid, ext,
                 start_second=None, end_second=None,
                 start_frame=None, end_frame=None,
                 chunk_len=300, fps=None, num_frames=32,
                 threads=1,
                 fast_rrc=False, rrc_params=(224, (0.5, 1.0)),
                 fast_rcc=False, rcc_params=(224, ),
                 jitter=False):
    """
    Load num_frames from a video clip.

    Accepts either time-based bounds (start_second / end_second + fps) or
    frame-based bounds (start_frame / end_frame).  Frame-based avoids any
    dependence on a nominal FPS value, which is preferable when the source
    video has variable or unreliable frame timing.
    """
    frame_based = start_frame is not None and end_frame is not None
    if not frame_based:
        assert fps is not None and fps > 0, \
            'fps is required when using time-based start_second/end_second'
        assert start_second is not None and end_second is not None
        # millisecond timestamps → seconds (SmartKitchen quirk)
        if start_second > 10000:
            start_second /= 1000.0
            end_second   /= 1000.0

    # Resolve the path: the directory of 30s chunks may be named either
    # "{vid}.{ext}" (e.g. output0.mp4) or "{vid}" (e.g. output0)
    path_with_ext = osp.join(root, '{}.{}'.format(vid, ext))
    path_no_ext   = osp.join(root, vid)

    if osp.isdir(path_with_ext):
        video_dir = path_with_ext
    elif osp.isdir(path_no_ext):
        video_dir = path_no_ext
    else:
        video_dir = None

    if video_dir is not None:
        # Kitchen chunks are named by start second in 30-second intervals.
        # For frame-based input we derive the chunk via the nominal 30 fps
        # (Kitchen recordings always have stable 30 fps; it's only other
        # datasets that may have variable FPS).
        _nominal_fps = fps if fps is not None else 30
        if frame_based:
            chunk_start_time = int((start_frame / _nominal_fps) // 30) * 30
            start_frame -= int(chunk_start_time * _nominal_fps)
            end_frame   -= int(chunk_start_time * _nominal_fps)
        else:
            chunk_start_time = int(start_second // 30) * 30
            start_second -= chunk_start_time
            end_second   -= chunk_start_time
        video_full_path = osp.join(video_dir, f"{chunk_start_time}.mp4")
    elif osp.isfile(path_no_ext):
        # CSV video_path already includes the extension (e.g. "clip_001.mp4")
        video_full_path = path_no_ext
    else:
        # CSV video_path has no extension — append it
        video_full_path = path_with_ext

    assert osp.exists(video_full_path), f"❌ can't find : {video_full_path}"

    vr = get_video_reader(
        video_full_path,
        num_threads=threads,
        fast_rrc=fast_rrc, rrc_params=rrc_params,
        fast_rcc=fast_rcc, rcc_params=rcc_params,
    )

    if frame_based:
        end_frame = min(end_frame, len(vr))
        if chunk_len != -1 and (end_frame - start_frame) > chunk_len:
            start_frame = np.random.randint(start_frame, end_frame - chunk_len + 1)
            end_frame = min(start_frame + chunk_len, len(vr))
    else:
        end_second = min(end_second, len(vr) / fps)
        total_duration_f = min((end_second - start_second) * fps, len(vr))
        if chunk_len == -1 or total_duration_f <= chunk_len:
            start_frame = int(np.round(start_second * fps))
            end_frame = min(start_frame + total_duration_f, len(vr))
        else:
            start_frame = np.random.randint(int(np.round(start_second * fps)), np.ceil(end_second * fps - chunk_len + 1))
            end_frame = min(start_frame + chunk_len, len(vr))

    frame_ids = get_frame_ids(start_frame, int(end_frame), num_frames=num_frames, jitter=jitter)

    assert max(frame_ids) < len(vr), f"Frame ID {max(frame_ids)} out of range for {video_full_path} (len={len(vr)})"
    try:
        frames = vr.get_batch(frame_ids).asnumpy()
    except decord.DECORDError as error:
        print(f"Decord Error on {video_full_path}: {error}")
        frames = vr.get_batch([0] * len(frame_ids)).asnumpy()

    return frames, frame_ids

def segmap_video_loader(root, vid, ext, frame_ids,
                 threads=1,
                 fast_rrc=False, rrc_params=(224, (0.5, 1.0)),
                 fast_rcc=False, rcc_params=(224, )):
    assert osp.exists(osp.join(root, '{}.{}'.format(vid, ext))), '{}.{} does not exist!'.format(vid, ext)

    vr = get_video_reader(
        osp.join(root, '{}.{}'.format(vid, ext)),
        num_threads=threads,
        fast_rrc=fast_rrc, rrc_params=rrc_params,
        fast_rcc=fast_rcc, rcc_params=rcc_params,
    )

    # load frames
    assert max(frame_ids) < len(vr)
    try:
        frames = vr.get_batch(frame_ids).asnumpy()
    except decord.DECORDError as error:
        print(error)
        frames = vr.get_batch([0] * len(frame_ids)).asnumpy()

    # return torch.from_numpy(frames.astype(np.float32))
    return frames

def segmap_array_loader(filename, frame_ids, input_dim=224):
    segmap_frames = np.load(filename, allow_pickle=True)
    assert max(frame_ids) < len(segmap_frames)
    try:
        frames = [np.expand_dims(segmap_frames[str(f_id)], axis=0) for f_id in frame_ids]
    except Exception as error:
        print(error)
        frames = [np.zeros((1, input_dim, input_dim), dtype=np.uint8) for _ in frame_ids]

    # Stack frames into a single numpy array instead of returning a list
    return np.concatenate(frames, axis=0) if frames else np.array([])

_ESK_CHUNK_SECS = 100
_ESK_CHUNK_FPS  = 30
_ESK_CHUNK_FRAMES = _ESK_CHUNK_SECS * _ESK_CHUNK_FPS  # 3000

_ESK_JOINTS = {'body_pose': 17, 'hand_pose': 42}
_ESK_DIMS   = {'wconf': 5, 'original': 3}


def esk_pose_reader(pose_root, component, pose_type,
                        start_s, end_s, clip_length, fps=30, jitter=False):
    """
    Load pose data from chunk .npy files.

    Files: {pose_root}/pose_3d_wconf_all/{component}/{chunk_id}.npy
    pose_root is already fully resolved by resolve_modality_root() in generic_dataset.py.
    Each .npy has shape (3000, n_joints, n_dims).

    Returns: np.ndarray of shape (clip_length, n_joints, n_dims)
    """
    subdir = 'pose_3d_wconf_all' if pose_type == 'wconf' else 'pose_3d'
    pose_dir = osp.join(pose_root, subdir, component)

    start_frame = int(start_s * _ESK_CHUNK_FPS)
    if jitter:
        total_frames = int((end_s - start_s) * _ESK_CHUNK_FPS)
        slack = max(0, total_frames - clip_length)
        if slack > 0:
            start_frame += np.random.randint(0, slack + 1)

    chunk_start_id = start_frame // _ESK_CHUNK_FRAMES
    chunk_end_id   = (start_frame + clip_length - 1) // _ESK_CHUNK_FRAMES

    n_joints = _ESK_JOINTS.get(component, 17)
    n_dims   = _ESK_DIMS.get(pose_type, 5)
    dummy_shape = (n_joints, n_dims)

    chunks = []
    for chunk_id in range(chunk_start_id, chunk_end_id + 1):
        chunk_file = osp.join(pose_dir, f'{chunk_id}.npy')
        if osp.exists(chunk_file):
            chunk_data = np.load(chunk_file).astype(np.float32)
        else:
            chunk_data = np.zeros((_ESK_CHUNK_FRAMES,) + dummy_shape, dtype=np.float32)
        chunks.append(chunk_data)

    all_frames = np.concatenate(chunks, axis=0)
    local_start = start_frame - chunk_start_id * _ESK_CHUNK_FRAMES
    result = all_frames[local_start : local_start + clip_length]

    if result.shape[0] < clip_length:
        pad = np.zeros((clip_length - result.shape[0],) + dummy_shape, dtype=np.float32)
        result = np.concatenate([result, pad], axis=0)

    return result