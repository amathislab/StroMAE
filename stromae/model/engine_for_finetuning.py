"""
engine_for_finetuning.py

This module provides the core training, validation, and testing logic for fine-tuning 
video classification models. 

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
import math
import os
import sys
from typing import Iterable, List, Optional

import numpy as np

import torch
try:
    import wandb
except ImportError:
    wandb = None
from timm.utils import ModelEma
from torcheval.metrics.functional import multilabel_accuracy, multiclass_accuracy
import torch.nn as nn
from tqdm import tqdm

import stromae.model.utils as utils
from timm.loss.cross_entropy import LabelSmoothingCrossEntropy


def _inference_autocast_dtype(device):
    """bfloat16 for no-grad passes where the hardware supports it, float16
    otherwise: pre-Ampere GPUs (e.g. V100) have no bf16 kernels, and conv3d in
    bf16 fails there with 'too many resources requested for launch'. Checks the
    compute capability rather than torch.cuda.is_bf16_supported(), which also
    counts emulated bf16 and so returns True on a V100."""
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
        return torch.float16
    return torch.bfloat16


def get_dataset_from_loader(data_loader):
    """
    Extract the underlying dataset from a data loader.
    Handles the case where the dataset is wrapped in a Subset.
    """
    dataset = data_loader.dataset
    # If the dataset is a Subset, unwrap it to get the underlying dataset
    while isinstance(dataset, torch.utils.data.Subset):
        dataset = dataset.dataset
    return dataset

def train_class_batch(model, inputs, targets, criterions_dict, weights_dict=None):
    outputs = model(inputs)
    losses_dict = {}
    total_loss = 0.0
    
    base_model = model.module if hasattr(model, 'module') else model
    
    for head_name in outputs.keys():
        if head_name not in targets:
            continue
        out = outputs[head_name]
        tgt = targets[head_name]
        w = weights_dict.get(head_name, 1.0)
        
        head_config = base_model.config.heads.get(head_name)
        if head_config is None:
            raise ValueError(f"Head '{head_name}' not found in model config")
        metric = head_config.get("metric", "multiclass")

        if metric == 'multilabel':
            criterion = criterions_dict[head_name]
            if isinstance(criterion, torch.nn.BCEWithLogitsLoss):
                if criterion.pos_weight is not None:
                    criterion.pos_weight = criterion.pos_weight.to(out.device)
                loss = w * criterion(out, tgt.float())
            else:  # CrossEntropyLoss on a multilabel head -> soft-target CE
                if getattr(criterion, 'weight', None) is not None:
                    criterion.weight = criterion.weight.to(out.device)
                tgt_soft = tgt.float()
                tgt_soft = tgt_soft / tgt_soft.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                loss = w * criterion(out, tgt_soft)

        else:
            criterion = criterions_dict[head_name]
            if hasattr(criterion, 'weight') and criterion.weight is not None:
                criterion.weight = criterion.weight.to(out.device)

            if tgt.dim() > 1 and tgt.shape[-1] > 1:
                # soft / one-hot target (N, C) → convert to hard integer labels
                tgt_ce = torch.argmax(tgt, -1)
            else:
                # already hard integer labels (N,)
                tgt_ce = tgt.long()

            loss = w * criterion(out, tgt_ce)

        losses_dict[head_name] = loss
        total_loss += loss

    losses_dict['total'] = total_loss
    return losses_dict, outputs


def get_loss_scale_for_deepspeed(model):
    optimizer = model.optimizer
    return optimizer.loss_scale if hasattr(
        optimizer, "loss_scale") else optimizer.cur_scale

def target_to_device(data, device):
    """Move tensor(s) to chosen device"""
    if isinstance(data, (list,tuple)):
        return [target_to_device(x, device) for x in data]
    return data.to(device, non_blocking=True, dtype=torch.half)

def compute_head_metrics(outputs_dict, targets_dict, losses_dict, data_loader_dataset_heads_mapping):
    acc_dict = {}
    loss_dict = {}

    for head_name, metric_info in data_loader_dataset_heads_mapping.items():
        if head_name not in outputs_dict or head_name not in targets_dict:
            continue

        metric_type = metric_info["metric"]
        out = outputs_dict[head_name]
        tgt = targets_dict[head_name]
        loss = losses_dict[head_name].float().item()

        if metric_type == "multilabel":
            if out.shape != tgt.shape:
                print(f"\nDimensions mismatch for head '{head_name}'!")
                print(f"Model (out) shape : {out.shape}")
                print(f"Dataset (tgt) shape : {tgt.shape}\n")

        if metric_type == "multiclass":
            acc = multiclass_accuracy(out.argmax(dim=-1), tgt).item()
            k = min(5, out.shape[-1])
            top5_acc = multiclass_accuracy(out, tgt.long(), k=k).item() if k > 1 else acc
            acc_dict[f"{head_name}_acc5"] = top5_acc

        elif metric_type == "multilabel":
            acc = multilabel_accuracy(torch.sigmoid(out), tgt, threshold=0.5, criteria="hamming").item()

        else:
            raise ValueError(f"Unknown metric type for head '{head_name}'")

        acc_dict[f"{head_name}_acc"] = acc
        loss_dict[f"{head_name}_loss"] = loss

    return acc_dict, loss_dict

def log_metrics(metric_logger, log_writer, acc_dict, loss_dict,
                loss_value, loss_scale_value, optimizer, grad_norm):

    # Basic losses
    metric_logger.update(loss=loss_value)
    metric_logger.update(loss_scale=loss_scale_value)

    for k, v in {**acc_dict, **loss_dict}.items():
        metric_logger.update(**{k: v})

    # Learning rate
    min_lr = min(group["lr"] for group in optimizer.param_groups)
    max_lr = max(group["lr"] for group in optimizer.param_groups)
    metric_logger.update(lr=max_lr)
    metric_logger.update(min_lr=min_lr)

    # Weight decay
    weight_decay_value = next((group["weight_decay"]
                               for group in optimizer.param_groups if group["weight_decay"] > 0), None)
    metric_logger.update(weight_decay=weight_decay_value)
    metric_logger.update(grad_norm=grad_norm)

    # Logging to external log_writer
    if log_writer is not None:
        log_writer.update(loss=loss_value, head="opt")
        log_writer.update(loss_scale=loss_scale_value, head="opt")
        log_writer.update(lr=max_lr, head="opt")
        log_writer.update(min_lr=min_lr, head="opt")
        log_writer.update(weight_decay=weight_decay_value, head="opt")
        log_writer.update(grad_norm=grad_norm, head="opt")

        for k, v in acc_dict.items():
            log_writer.update(**{k: v}, head=k.replace("_acc", ""))
        for k, v in loss_dict.items():
            log_writer.update(**{k: v}, head=k.replace("_loss", ""))

        log_writer.set_step()

def log_validation_metrics(metric_logger, acc_dict, loss_dict, loss_value, batch_size):

    metric_logger.update(loss=loss_value)

    for k, v in loss_dict.items():
        metric_logger.update(**{k: v})

    for k, v in acc_dict.items():
        metric_logger.meters[k].update(v, n=batch_size)

def train_one_epoch(model: torch.nn.Module,
                    criterions: torch.nn.Module, 
                    head_loss_weights: Iterable,
                    data_loader: Iterable,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device,
                    epoch: int,
                    head_idx: List[int],
                    loss_scaler,
                    args,
                    max_norm: float = 0,
                    model_ema: Optional[ModelEma] = None,
                    log_writer=None,
                    start_steps=None,
                    lr_schedule_values=None,
                    wd_schedule_values=None,
                    num_training_steps_per_epoch=None,
                    update_freq=None):
    """
    Train the model for a single epoch.
    """

    # Set to train mode at start of every epoch
    model.train(True)

    # Logging
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    metric_logger.add_meter('min_lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))

    if loss_scaler is None:
        model.zero_grad()
        model.micro_steps = 0
    else:
        optimizer.zero_grad()

    dataset = get_dataset_from_loader(data_loader)
    id_to_label = {v["head_id"]: k for k, v in dataset.heads_mapping.items()}

    pbar = tqdm(enumerate(data_loader), total=len(data_loader),
                desc=f"Epoch {epoch}", ncols=110,
                disable=not utils.is_main_process())

    # Epoch loop
    for data_iter_step, (batch_data, targets_list, sample_idx) in pbar:
        step = data_iter_step // update_freq
        if step >= num_training_steps_per_epoch:
            continue
        it = start_steps + step  # global training iteration

        if (lr_schedule_values is not None or wd_schedule_values is not None) and data_iter_step % update_freq == 0:
            for param_group in optimizer.param_groups:
                if lr_schedule_values is not None:
                    param_group["lr"] = lr_schedule_values[it] * param_group["lr_scale"]
                if wd_schedule_values is not None and param_group["weight_decay"] > 0:
                    param_group["weight_decay"] = wd_schedule_values[it]

        inputs = {}
        for mod_name, mod_tensor in batch_data.items():
            inputs[mod_name] = mod_tensor.to(device, non_blocking=True)

        if getattr(args, 'num_segment', 1) > 1:
            for key in inputs.keys():
                inputs[key] = inputs[key].view((-1, ) + inputs[key].size()[2:])

        targets = {}
        weights = {}
        criterions_dict = {}
        
        for i, hid in enumerate(head_idx):
            head_name = id_to_label.get(hid)
            if head_name is not None and head_name in targets_list:
                targets[head_name] = target_to_device(targets_list[head_name], device)
                weights[head_name] = head_loss_weights[i]
                criterions_dict[head_name] = criterions[i]

        # Forward pass & Loss calculation
        with torch.amp.autocast(str(device)):
            losses_dict, output_dict = train_class_batch(model, inputs, targets, criterions_dict, weights)
        
        loss = losses_dict['total']
        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            import sys
            sys.exit(1)
        
        # Optimization step
        if loss_scaler is None:
            loss /= update_freq
            model.backward(loss)
            grad_norm = model.get_global_grad_norm()
            model.step()

            if (data_iter_step + 1) % update_freq == 0:
                if model_ema is not None:
                    model_ema.update(model)
            loss_scale_value = get_loss_scale_for_deepspeed(model)
        else:
            is_second_order = hasattr(optimizer, 'is_second_order') and optimizer.is_second_order
            loss /= update_freq
            grad_norm = loss_scaler(loss,
                                    optimizer,
                                    clip_grad=max_norm,
                                    parameters=model.parameters(),
                                    create_graph=is_second_order,
                                    update_grad=(data_iter_step + 1) % update_freq == 0)
            if (data_iter_step + 1) % update_freq == 0:
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)
            # the scaler disables itself without CUDA and then has no "scale"
            loss_scale_value = loss_scaler.state_dict().get("scale", 1.0)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        acc_dict, loss_dict_metrics = compute_head_metrics(
            output_dict, targets, losses_dict, dataset.heads_mapping
        )

        log_metrics(
            metric_logger, log_writer,
            acc_dict, loss_dict_metrics,
            loss_value, loss_scale_value,
            optimizer, grad_norm
        )

        if utils.is_main_process():
            postfix = {'loss': f'{loss_value:.3f}'}
            for k, v in acc_dict.items():
                if k.endswith('_acc') and not k.endswith('_acc5'):
                    postfix[k.replace('_acc', '')] = f'{v:.3f}'
            postfix['lr'] = f'{optimizer.param_groups[0]["lr"]:.1e}'
            pbar.set_postfix(postfix)
            if (data_iter_step + 1) % (update_freq * 50) == 0:
                pct = 100.0 * (data_iter_step + 1) / len(data_loader)
                parts = " | ".join(f"{k}={v}" for k, v in postfix.items())
                tqdm.write(f"[Epoch {epoch}] {data_iter_step+1}/{len(data_loader)} ({pct:.1f}%) | {parts}")

        if (data_iter_step + 1) % (update_freq * 10) == 0 and utils.is_main_process():
            log_dict = {"train_loss": metric_logger.meters["loss"].median,
                        "step": start_steps + step}
            for k, meter in metric_logger.meters.items():
                if k not in ("loss", "lr", "min_lr", "weight_decay", "grad_norm", "loss_scale"):
                    log_dict[k] = meter.median
            if wandb is not None and wandb.run is not None:
                wandb.log(log_dict)

    # Gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def _average_precision(scores, labels):
    """sklearn-equivalent average precision for one class (no external dep).

    scores, labels: 1-D numpy arrays; labels in {0, 1}. Returns None if the
    class has no positive example (so it is skipped from the macro mean,
    matching compute_map.py / the paper convention).
    """
    order = np.argsort(-scores, kind='mergesort')
    labels = labels[order].astype(np.float64)
    n_pos = labels.sum()
    if n_pos == 0:
        return None
    cum_tp = np.cumsum(labels)
    precision_at_k = cum_tp / (np.arange(len(labels)) + 1.0)
    return float((precision_at_k * labels).sum() / n_pos)


def _head_mean_ap(logits, targets, metric):
    """Macro mAP for one head over its accumulated validation logits.

    logits : (N, C) float
    targets: (N, C) multi-hot for multilabel, or (N,) class index for multiclass
    """
    logits = logits.astype(np.float64)
    if metric == 'multilabel':
        scores = 1.0 / (1.0 + np.exp(-logits))
        tgt_mat = targets.astype(np.float64)
    else:
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores = e / e.sum(axis=1, keepdims=True)
        n, c = logits.shape
        tgt_mat = np.zeros((n, c), dtype=np.float64)
        idx = targets.astype(int)
        ok = (idx >= 0) & (idx < c)
        tgt_mat[np.arange(n)[ok], idx[ok]] = 1.0
    aps = [ap for k in range(scores.shape[1])
           if (ap := _average_precision(scores[:, k], tgt_mat[:, k])) is not None]
    return float(np.mean(aps)) if aps else 0.0


@torch.no_grad()
def validation_one_epoch(data_loader, model, criterions, head_loss_weights, head_idx, device: torch.device):
    """
    Validate the model for a single epoch.
    Returns (stats_dict, per_class_acc) where per_class_acc maps
    head_name -> {class_idx: accuracy}. stats_dict includes per-head mAP
    ('{head}_mAP') and their mean ('mAP'), computed over the whole val set.
    """
    metric_logger = utils.MetricLogger(delimiter="  ")

    model.eval()

    dataset = get_dataset_from_loader(data_loader)
    id_to_label = {v["head_id"]: k for k, v in dataset.heads_mapping.items()}

    # Accumulators for per-class accuracy
    all_preds   = {}  
    all_targets = {}  

    # Accumulators for mAP (whole-set ranking metric): raw logits + targets, for every head (multilabel and multiclass).
    all_logits  = {}  
    all_map_tgts = {}  

    pbar = tqdm(data_loader, desc="Val", ncols=110, disable=not utils.is_main_process())
    for batch in pbar:
        batch_data = batch[0]
        targets_list = batch[1]

        inputs = {}
        for mod_name, mod_tensor in batch_data.items():
            inputs[mod_name] = mod_tensor.to(device, non_blocking=True)

        targets = {}
        weights = {}
        criterions_dict = {}

        for i, hid in enumerate(head_idx):
            head_name = id_to_label.get(hid)
            if head_name is not None:
                targets[head_name] = target_to_device(targets_list[head_name], device)
                weights[head_name] = head_loss_weights[i]
                criterions_dict[head_name] = criterions[i]

        with torch.amp.autocast(str(device), dtype=_inference_autocast_dtype(device)):
            losses_dict, output_dict = train_class_batch(model, inputs, targets, criterions_dict, weights)

        loss_value = losses_dict['total'].item()

        if not math.isfinite(loss_value):
            print(f"[val] WARNING: skipping batch with non-finite loss={loss_value}")
            continue

        acc_dict, loss_dict_metrics = compute_head_metrics(
            output_dict, targets, losses_dict, dataset.heads_mapping
        )

        # Accumulate for per-class accuracy (multiclass heads) and for mAP (all heads)
        for head_name, out in output_dict.items():
            if head_name not in targets:
                continue
            metric = dataset.heads_mapping.get(head_name, {}).get("metric", "multiclass")
            tgt = targets[head_name]

            # mAP accumulation: raw logits + target (multi-hot for multilabel,
            # class index for multiclass)
            all_logits.setdefault(head_name, []).append(out.detach().cpu().float())
            map_tgt = tgt
            if metric != "multilabel" and map_tgt.dim() > 1 and map_tgt.shape[-1] > 1:
                map_tgt = map_tgt.argmax(dim=-1)
            all_map_tgts.setdefault(head_name, []).append(map_tgt.detach().cpu())

            if metric != "multiclass":
                continue
            all_preds.setdefault(head_name, []).append(out.argmax(dim=-1).cpu())
            all_targets.setdefault(head_name, []).append(tgt.long().cpu() if tgt.dim() == 1
                                                         else tgt.argmax(dim=-1).cpu())

        first_head_name = list(output_dict.keys())[0]
        batch_size = len(output_dict[first_head_name])

        log_validation_metrics(metric_logger, acc_dict, loss_dict_metrics, loss_value, batch_size)

        if utils.is_main_process():
            postfix = {'loss': f'{loss_value:.3f}'}
            for k, v in acc_dict.items():
                if k.endswith('_acc') and not k.endswith('_acc5'):
                    postfix[k.replace('_acc', '')] = f'{v:.3f}'
            pbar.set_postfix(postfix)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()

    acc_keys = [k for k in metric_logger.meters if k.endswith('_acc')]
    summary = " ".join(f"{k} {metric_logger.meters[k].global_avg:.3f}" for k in acc_keys)
    print(f"* {summary} loss {metric_logger.loss.global_avg:.3f}")

    # Compute per-class accuracy from accumulated predictions
    per_class_acc = {}
    for head_name in all_preds:
        preds = torch.cat(all_preds[head_name])
        tgts  = torch.cat(all_targets[head_name])
        num_classes = int(tgts.max().item()) + 1
        per_class_acc[head_name] = {
            c: (preds[tgts == c] == c).float().mean().item()
            for c in range(num_classes) if (tgts == c).sum() > 0
        }

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    # ── mAP per head, over the whole validation set ──────────────────────────
    # Gather the accumulated logits/targets across ranks so every process
    # computes the same mAP on the full val set (dist_eval shards it).
    world_size = utils.get_world_size()
    head_maps = {}
    for head_name in all_logits:
        logits = torch.cat(all_logits[head_name]).numpy()
        map_tgt = torch.cat(all_map_tgts[head_name]).numpy()
        if world_size > 1:
            gathered = [None] * world_size
            torch.distributed.all_gather_object(gathered, (logits, map_tgt))
            logits  = np.concatenate([g[0] for g in gathered], axis=0)
            map_tgt = np.concatenate([g[1] for g in gathered], axis=0)
        metric = dataset.heads_mapping.get(head_name, {}).get("metric", "multiclass")
        head_maps[head_name] = _head_mean_ap(logits, map_tgt, metric)

    for head_name, m in head_maps.items():
        stats[f"{head_name}_mAP"] = m
    if head_maps:
        stats["mAP"] = float(np.mean(list(head_maps.values())))

    return stats, per_class_acc


@torch.no_grad()
def extract_features(data_loader, model, device, output_dir):
    """
    Run forward_features() on every sample, then save one .npy per track/session.

    Grouping: dirname(video_path) — for MammAlps this is the animal track
    (S1_C2_E131_V0298_ID1_T1), for ESK this is the cooking session directory.
    Within each group, clips are sorted by start_s before saving.

    Output: one {group_id}.npy of shape (n_clips, D) per group in output_dir.
    """
    model.eval()
    base_model = model.module if hasattr(model, 'module') else model
    dataset = get_dataset_from_loader(data_loader)

    # Accumulate (feature, video_path, start_s) per sample
    records = []  # list of (feature_np, group_id, start_s)

    for batch in tqdm(data_loader, desc="Extracting features", ncols=110, disable=not utils.is_main_process()):
        batch_data, targets_list, sample_idx = batch

        inputs = {mod_name: mod_tensor.to(device, non_blocking=True)
                  for mod_name, mod_tensor in batch_data.items()}

        with torch.amp.autocast(str(device), dtype=_inference_autocast_dtype(device)):
            features = base_model.forward_features(inputs)

        features_np = features.cpu().float().numpy()

        for i, idx in enumerate(sample_idx):
            row = dataset.samples[idx.item()]
            video_path = row.get('video_path', row.get('vid_path', ''))
            group_id = os.path.dirname(video_path) or os.path.splitext(os.path.basename(video_path))[0]
            start_s = float(row.get('start_s', row.get('start_timestamp', row.get('Start', 0.0))))
            records.append((features_np[i], group_id, start_s))

    if not utils.is_main_process():
        return

    # Group by track/session, sort by time, save one .npy per group
    groups = {}
    for feat, group_id, start_s in records:
        groups.setdefault(group_id, []).append((start_s, feat))

    os.makedirs(output_dir, exist_ok=True)
    for group_id, entries in groups.items():
        entries.sort(key=lambda x: x[0])
        arr = np.stack([f for _, f in entries])  # (n_clips, D)
        safe_name = group_id.replace('/', '_').replace('\\', '_')
        out_path = os.path.join(output_dir, f'{safe_name}.npy')
        np.save(out_path, arr)

    print(f"Saved {len(groups)} feature files to {output_dir}")


@torch.no_grad()
def final_test(data_loader, model, criterions, head_loss_weights, head_idx, device, file, head_indexes, max_samples=None):
    """
    Perform final testing on the model and save results to a file.
    """
    metric_logger = utils.MetricLogger(delimiter="  ")

    model.eval()
    final_result = []

    dataset = get_dataset_from_loader(data_loader)
    id_to_label = {v["head_id"]: k for k, v in dataset.heads_mapping.items()}

    # inverted label mapping: {head: {class_idx: class_name}}
    idx_to_name = {}
    if hasattr(dataset, 'label_mapping') and dataset.label_mapping:
        for head_name, name_to_idx in dataset.label_mapping.items():
            idx_to_name[head_name] = {v: k for k, v in name_to_idx.items()}

    csv_rows = []

    samples_seen = 0
    for batch in tqdm(data_loader, desc="Test", ncols=110, disable=not utils.is_main_process()):
        batch_data = batch[0]
        targets_list = batch[1]
        ids = batch[2]

        inputs = {}
        for mod_name, mod_tensor in batch_data.items():
            inputs[mod_name] = mod_tensor.to(device, non_blocking=True)

        targets = {}
        weights = {}
        criterions_dict = {}

        for i, hid in enumerate(head_idx):
            head_name = id_to_label.get(hid)
            if head_name is not None:
                targets[head_name] = target_to_device(targets_list[head_name], device)
                weights[head_name] = head_loss_weights[i]
                criterions_dict[head_name] = criterions[i]

        with torch.amp.autocast(str(device)):
            losses_dict, output_dict = train_class_batch(model, inputs, targets, criterions_dict, weights)

        first_head_name = list(output_dict.keys())[0]
        batch_size = len(output_dict[first_head_name])

        for i in range(batch_size):
            out_list = []
            tgt_list = []

            for hid in head_idx:
                hname = id_to_label.get(hid)
                if hname and hname in output_dict and hname in targets:
                    out_list.append(str(output_dict[hname].data[i].float().cpu().numpy().tolist()))
                    tgt_list.append(str(targets[hname].data[i].cpu().numpy().tolist()))

            output_str = "\t".join(out_list)
            target_str = "\t".join(tgt_list)
            
            sample_info = data_loader.dataset.samples[ids[i]]
    
            if isinstance(sample_info, dict):
                sample_id = str(sample_info.get('video_id', sample_info.get('video', ids[i].item())))
                test_segment_id = str(sample_info.get('segment_id', '0'))
            else:
                sample_id = str(sample_info[0]) if len(sample_info) > 0 else str(ids[i].item())
                test_segment_id = str(sample_info[1]) if len(sample_info) > 1 else str(ids[i].item())
            final_str = "{}\t{}\t{}\t{}\t{}\n".format(ids[i], str(sample_id), str(test_segment_id), output_str, target_str)
            final_result.append(final_str)

            # human-readable CSV row
            row = {'sample_idx': ids[i].item(), 'video_id': sample_id, 'segment_id': test_segment_id}
            raw_sample = data_loader.dataset.samples[ids[i].item()] if hasattr(data_loader.dataset, 'samples') else {}
            if isinstance(raw_sample, dict):
                row['video_path'] = raw_sample.get('video_path', raw_sample.get('vid_path', ''))
                if raw_sample.get('start_frame') is not None:
                    fps = 30.0
                    start_s_val = int(float(raw_sample['start_frame'])) / fps
                    end_s_val = int(float(raw_sample.get('end_frame', 0))) / fps
                else:
                    start_s_val = float(raw_sample.get('start_s', raw_sample.get('start_timestamp', raw_sample.get('Start', 0))) or 0)
                    end_s_val = float(raw_sample.get('end_s', raw_sample.get('end_timestamp', raw_sample.get('End', 0))) or 0)
                row['start_s'] = f"{start_s_val:.2f}"
                row['end_s'] = f"{end_s_val:.2f}"
                chunk_start = int(start_s_val // 30) * 30
                row['chunk_file'] = os.path.join(row['video_path'], f"{chunk_start}.mp4")
                row['clip_start_s'] = f"{start_s_val - chunk_start:.2f}"
                row['clip_end_s'] = f"{end_s_val - chunk_start:.2f}"
            heads_mapping = data_loader.dataset.heads_mapping
            for hid in head_idx:
                hname = id_to_label.get(hid)
                if hname and hname in output_dict and hname in targets:
                    logits = output_dict[hname][i].float()
                    tgt = targets[hname][i]
                    i2n = idx_to_name.get(hname, {})
                    metric = heads_mapping.get(hname, {}).get('metric', 'multiclass')

                    if metric == 'multilabel' or tgt.numel() > 1:
                        # multi-hot target: report the set of active/predicted labels
                        probs = torch.sigmoid(logits)
                        pred_set = (probs > 0.5).nonzero(as_tuple=True)[0].tolist()
                        true_set = (tgt > 0.5).nonzero(as_tuple=True)[0].tolist()
                        row[f'{hname}_true'] = ";".join(i2n.get(t, str(t)) for t in true_set)
                        row[f'{hname}_pred'] = ";".join(i2n.get(p, str(p)) for p in pred_set)
                        row[f'{hname}_correct'] = set(pred_set) == set(true_set)
                    else:
                        probs = torch.softmax(logits, dim=-1)
                        pred_idx = logits.argmax().item()
                        true_idx = int(tgt.item())
                        row[f'{hname}_true'] = i2n.get(true_idx, str(true_idx))
                        row[f'{hname}_pred'] = i2n.get(pred_idx, str(pred_idx))
                        row[f'{hname}_conf'] = f'{probs[pred_idx].item():.3f}'
                        row[f'{hname}_correct'] = pred_idx == true_idx
            csv_rows.append(row)
        
        loss_value = losses_dict['total'].item()

        acc_dict, loss_dict_metrics = compute_head_metrics(
            output_dict, targets, losses_dict, data_loader.dataset.heads_mapping
        )
        
        log_validation_metrics(metric_logger, acc_dict, loss_dict_metrics, loss_value, batch_size)
        samples_seen += batch_size
        if max_samples is not None and samples_seen >= max_samples:
            break

    with open(file, 'w') as f:
        for line in final_result:
            f.write(line)

    if csv_rows and utils.is_main_process():
        csv_file = os.path.splitext(file)[0] + '_predictions.csv'
        fieldnames = list(csv_rows[0].keys())
        with open(csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"Predictions saved to {csv_file}")

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()

    acc_keys = [k for k in metric_logger.meters if k.endswith('_acc')]
    summary = " ".join(f"{k} {metric_logger.meters[k].global_avg:.3f}" for k in acc_keys)
    print(f"* {summary} loss {metric_logger.loss.global_avg:.3f}")

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


