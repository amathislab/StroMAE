"""
datasets.py

This module provides functionality to build datasets for training, validation, 
and testing splits. It includes utilities for generating label mappings.

Derived from VideoMAE (https://github.com/MCG-NJU/VideoMAE, CC BY-NC 4.0),
by way of InternVideo, which builds on the BEiT (MIT), timm, DeiT and DINO
(Apache 2.0) code bases:
- https://github.com/microsoft/unilm/tree/master/beit
- https://github.com/rwightman/pytorch-image-models/tree/master/timm
- https://github.com/facebookresearch/deit
- https://github.com/facebookresearch/dino
- https://github.com/OpenGVLab/InternVideo
"""

import csv
from pathlib import Path
from .generic_dataset import FlexibleMultiModalDataset
from torchvision import transforms
from stromae.transforms.video_transforms import (
    transforms_imagenet_train,
    ResizeVideo,
    CenterCropVideo,
    ToTensorVideo,
    NormalizeVideo,
    Compose
)



def build_dataset(mode: str, args, dataset_config, training_config):
    """
    Build datasets for training, validation, and testing splits.

    Args:
        mode (str): The mode of the dataset. Must be one of ['train', 'validation', 'test'].
        args (Namespace): Flattened dataset_config + training_config fields, plus any extra
            runtime attributes (e.g. fps) — forwarded as-is to FlexibleMultiModalDataset.
        dataset_config (DatasetConfig): where this dataset's files live and how to parse its CSV.
        training_config (TrainingConfig): which modalities/heads this run trains on.

    Returns:
        tuple: (dataset, label_mapping, nb_classes, heads_mapping) — dataset is None (with
        empty label_mapping/nb_classes/heads_mapping) if the split's CSV file is absent.
    """
    filename = 'val.csv' if mode == 'validation' else f'{mode}.csv'
    anno_path = Path(args.anno_path) / filename

    if not anno_path.exists():
        if mode == 'train':
            raise FileNotFoundError(f"train.csv not found at {anno_path}.")
        print(f"[build_dataset] {filename} not found at {anno_path} — skipping {mode} split.")
        return None, {}, [], {}

    if mode == 'train':
        auto_augment = getattr(args, 'aa', None)
        if auto_augment == 'none':
            auto_augment = None
        transform = transforms_imagenet_train(
            img_size=training_config.input_size,
            auto_augment=auto_augment,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            color_jitter=args.color_jitter,
        )
    else:
        transform = Compose([
            ResizeVideo(training_config.input_size, interpolation=3),
            CenterCropVideo(training_config.input_size),
            ToTensorVideo(),
            NormalizeVideo(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    all_anno_paths = [
        Path(args.anno_path) / 'train.csv',
        Path(args.anno_path) / 'val.csv',
        Path(args.anno_path) / 'test.csv'
    ]
    valid_anno_paths = [p for p in all_anno_paths if p.exists()]

    label_mapping = generate_label_map(dataset_config, training_config, valid_anno_paths)

    # Auto-derive num_classes from the label map for any head that omitted it.
    # Mutates training_config.heads in place (training_config is fresh per Run,
    # never a shared registry object) so create_model() sees the resolved value.
    for head_name, head_cfg in training_config.heads.items():
        if head_cfg.get('num_classes') is None:
            derived = len(label_mapping.get(head_name, {}))
            if derived == 0:
                raise ValueError(
                    f"Could not derive num_classes for head '{head_name}': "
                    f"no labels found in CSV column '{training_config.get_csv_column(head_name)}'."
                )
            head_cfg['num_classes'] = derived
            print(f"[build_dataset] head '{head_name}': auto-derived num_classes={derived}")

    label_mapping_used = {}
    heads_mapping_used = {}

    for head_id, (head_name, head_cfg) in enumerate(training_config.heads.items()):
        csv_col = training_config.get_csv_column(head_name)
        label_mapping_used[head_name] = label_mapping.get(head_name, {})
        heads_mapping_used[head_name] = {
            "head_id": head_id,
            "metric": head_cfg.get("metric", "multiclass"),
            "csv_column": csv_col,
        }

    nb_classes = [training_config.get_num_classes_for_head(h) for h in training_config.heads.keys()]

    dataset = FlexibleMultiModalDataset(
        dataset_config=dataset_config,
        training_config=training_config,
        anno_path=anno_path,
        mode=mode,
        label_mapping=label_mapping_used,
        heads_mapping=heads_mapping_used,
        nb_classes=nb_classes,
        transform=transform,
        **{k: v for k, v in vars(args).items() if k not in {"anno_path"}}
    )

    return dataset, label_mapping_used, nb_classes, heads_mapping_used


def generate_label_map(dataset_config, training_config, annotation_paths):
    """
    Scan CSV files and build a {label: index} mapping for each head.
    Each head reads from the CSV column given by training_config.get_csv_column(head_name),
    which defaults to the head name itself.
    """
    target_heads = list(training_config.heads.keys())
    labels_set = {head: set() for head in target_heads}
    # head_name → CSV column name
    csv_columns = {head: training_config.get_csv_column(head) for head in target_heads}

    delimiter = dataset_config.csv_delimiter

    for f in annotation_paths:
        with open(f, 'r', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile, delimiter=delimiter)

            for row in reader:
                for head in target_heads:
                    col = csv_columns[head]
                    if col not in row:
                        continue
                    raw_value = row[col]

                    if ';' in raw_value:
                        items = raw_value.split(';')
                    elif ',' in raw_value:
                        items = raw_value.split(',')
                    else:
                        items = [raw_value]

                    for item in items:
                        item = item.strip()
                        if item and item.lower() != 'none':
                            labels_set[head].add(item)

    label_mapping = {}
    for head in target_heads:
        sorted_labels = sorted(list(labels_set[head]))
        label_mapping[head] = {label: i for i, label in enumerate(sorted_labels)}

    return label_mapping



