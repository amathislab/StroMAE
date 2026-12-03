"""
finetuning.py — fine-tune and evaluate a multimodal StroMAE model.

Supports distributed training, configurable augmentation, and multiple
optimization techniques. Entry points: ``cli_main()`` (CLI / console script),
``Run.finetune()`` (the ``stromae.init()`` API, in ``stromae/run.py``), and
``main()`` directly for programmatic use.

Derived from VideoMAE (https://github.com/MCG-NJU/VideoMAE, CC BY-NC 4.0),
by way of InternVideo, which builds on the BEiT (MIT), timm, DeiT and DINO
(Apache 2.0) code bases:
- https://github.com/microsoft/unilm/tree/master/beit
- https://github.com/rwightman/pytorch-image-models/tree/master/timm
- https://github.com/facebookresearch/deit
- https://github.com/facebookresearch/dino
- https://github.com/OpenGVLab/InternVideo
"""

import argparse
import dataclasses
import datetime
import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from timm.loss import LabelSmoothingCrossEntropy
from timm.models import create_model
from timm.utils import ModelEma
from stromae.config import DatasetConfig, RunConfig, TrainingConfig
from stromae.model.modeling_finetune import get_sinusoid_encoding_table
from stromae.model import utils
from stromae.datasets.samplers import DistributedBalancingSampler
from stromae.datasets.datasets import build_dataset
from stromae.datasets.generic_dataset import FlexibleMultiModalDataset, collate_fn_video_audio_segmap
from stromae.model.engine_for_finetuning import (
    extract_features,
    final_test,
    get_dataset_from_loader,
    train_one_epoch,
    validation_one_epoch,
)
from stromae.model.optim_factory import (
    LayerDecayValueAssigner,
    create_optimizer,
    get_parameter_groups,
)
from stromae.training_logger import print_epoch_summary, print_test_summary


def main(
    dataset_config: DatasetConfig,
    training_config: TrainingConfig,
):
    """Fine-tune a StroMAE model for multimodal video classification.

    Can be called from the CLI (via ``get_args()``/``cli_main()``) or
    programmatically via :func:`stromae.init`/``Run.finetune()``.

    Parameters
    ----------
    dataset_config : DatasetConfig
        Where this dataset's files live and how to parse its annotation CSV.
    training_config : TrainingConfig
        Which modalities/heads this run trains on, plus every optimizer,
        schedule and augmentation hyperparameter.
    """
    training_config.validate()
    training_config = training_config.resolve_head_settings()
    args = SimpleNamespace(**dataclasses.asdict(dataset_config), **dataclasses.asdict(training_config))

    if args.enable_deepspeed:
        import deepspeed
        ds_init = deepspeed.initialize
        print("DeepSpeed is enabled!")
    else:
        ds_init = None

    utils.init_distributed_mode(args)
    if ds_init is not None:
        utils.create_ds_config(args)

    if args.use_wandb and utils.is_main_process():
        import wandb
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config={
                "learning_rate": args.lr,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "model": args.model,
                "optimizer": args.opt,
                "weight_decay": args.weight_decay,
                "warmup_epochs": args.warmup_epochs,
            }
        )

    if args.video_path is None or args.anno_path is None:
        raise ValueError(
            "video_path and anno_path must be set in the 'dataset:' section of your "
            "config file before training can start."
        )

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # Create train, val and test datasets
    dataset_train, mapping, nb_classes, head_indexes = build_dataset(
        mode="train", args=args, dataset_config=dataset_config, training_config=training_config)
    print("Number of classes: ", nb_classes)
    with open(os.path.join(args.output_dir, "labels_mapping.json"), "w") as f:
        json.dump(mapping, f)

    if args.disable_eval_during_finetuning:
        dataset_val = None
    else:
        dataset_val, _, _, _ = build_dataset(
            mode="validation", args=args, dataset_config=dataset_config, training_config=training_config)
    dataset_test, _, _, _ = build_dataset(
        mode="test", args=args, dataset_config=dataset_config, training_config=training_config)

    # Training sampler
    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()

    if args.balancing_sampling:
        sampler_train = DistributedBalancingSampler(
            dataset=dataset_train, 
            num_replicas=num_tasks,
            rank=global_rank,
            replacement=True,
            smoothing_factor=args.balancing_sampling_smoothing
        )
    else:
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train,
            num_replicas=num_tasks,
            rank=global_rank,
            shuffle=True)
    print("Sampler_train = %s" % type(sampler_train))
    
    # Test and validation set samplers
    if args.dist_eval and dataset_val is not None:
        if len(dataset_val) % num_tasks != 0:
            print(
                'Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                'This will slightly alter validation results as extra duplicate entries are added to achieve '
                'equal num of samples per-process.')
        sampler_val = torch.utils.data.DistributedSampler(
            dataset_val,
            num_replicas=num_tasks,
            rank=global_rank,
            shuffle=False)
        
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val) if dataset_val is not None else None
    
    sampler_test = torch.utils.data.DistributedSampler(
        dataset_test,
        num_replicas=1,
        rank=0,
        shuffle=False) if dataset_test is not None else None

    # Logger
    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = utils.TensorboardLogger(log_dir=args.log_dir)
    else:
        log_writer = None

    if isinstance(dataset_train, FlexibleMultiModalDataset):
        collate_func = collate_fn_video_audio_segmap
    else:
        collate_func = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        collate_fn=collate_func,
        persistent_workers=args.num_workers > 0)

    # Val dataloader
    if dataset_val is not None:
        data_loader_val = torch.utils.data.DataLoader(
            dataset_val,
            sampler=sampler_val,
            batch_size=int(1.5 * args.batch_size),
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            collate_fn=collate_func,
            drop_last=False,
            persistent_workers=args.num_workers > 0)
    else:
        data_loader_val = None

    # Test dataloader
    if dataset_test is not None:
        data_loader_test = torch.utils.data.DataLoader(
            dataset_test,
            sampler=sampler_test,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=collate_func,
            pin_memory=args.pin_mem,
            drop_last=False,
            persistent_workers=args.num_workers > 0)
    else:
        data_loader_test = None

    model = create_model(
        args.model,
        pretrained=False,
        training_config=training_config,
        img_size=training_config.input_size,
        audio_size=(args.audio_length, args.melbins),
        patch_size=16,
        in_chans=3,
        segmap_chans=args.num_classes_segmap,
        segmap_one_hot=args.segmap_one_hot,
        embed_dim=args.embed_dim,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        attn_drop_rate=args.attn_drop_rate,
        head_drop_rate=args.head_drop_rate,
        use_mean_pooling=args.use_mean_pooling,
        init_scale=args.init_scale,
        with_cp=args.with_checkpoint,
        all_frames=training_config.num_frames,
        tubelet_size=args.tubelet_size,
        segmap_tubelet_size=args.segmap_tubelet_size
    )

    # Loading pretrained model weights
    if args.finetune:
        if args.finetune.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(args.finetune,
                                                            map_location='cpu',
                                                            check_hash=True)
        else:
            checkpoint = torch.load(args.finetune, map_location='cpu')
        

        print("Load ckpt from %s" % args.finetune)
        checkpoint_model = None
        for model_key in args.model_key.split('|'):
            if model_key in checkpoint:
                checkpoint_model = checkpoint[model_key]
                print("Load state_dict by model_key = %s" % model_key)
                break
        if checkpoint_model is None:
            checkpoint_model = checkpoint
        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and k not in state_dict:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]
                continue
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        all_keys = list(checkpoint_model.keys())
        new_dict = OrderedDict()
        for key in all_keys:
            if key.startswith('backbone.'):
                new_dict[key[9:]] = checkpoint_model[key]
            elif key.startswith('encoder.'):
                new_dict[key[8:]] = checkpoint_model[key]
            else:
                new_dict[key] = checkpoint_model[key]
        checkpoint_model = new_dict
        if 'patch_embed.proj.weight' in checkpoint_model:
            checkpoint_model['modalities.video.patch_embed.proj.weight'] = checkpoint_model.pop('patch_embed.proj.weight')
            checkpoint_model['modalities.video.patch_embed.proj.bias'] = checkpoint_model.pop('patch_embed.proj.bias')
        pos_embed_loaded_from_ckpt = set()
        if 'pos_embed' in checkpoint_model:
            ckpt_pos = checkpoint_model.pop('pos_embed')
            model_pos_shape = model.state_dict()['pos_embeds.video'].shape  # (1, 1568, 768)
            if ckpt_pos.shape[1] == model_pos_shape[1] + 1:
                # Checkpoint has CLS token at position 0 — strip it
                ckpt_pos = ckpt_pos[:, 1:, :]
            if ckpt_pos.shape == model_pos_shape:
                checkpoint_model['pos_embeds.video'] = ckpt_pos
                pos_embed_loaded_from_ckpt.add('video')
            else:
                print(f"pos_embed shape mismatch: ckpt={ckpt_pos.shape} vs model={model_pos_shape}, skipping")
        if 'norm.weight' in checkpoint_model:
            checkpoint_model['fc_norm.weight'] = checkpoint_model.pop('norm.weight')
            checkpoint_model['fc_norm.bias']   = checkpoint_model.pop('norm.bias')
        utils.load_state_dict(model,
                              checkpoint_model,
                              prefix=args.model_prefix)

        # Only fall back to sinusoidal init for modalities whose pos_embed was NOT loaded from checkpoint
        with torch.no_grad():
            for mod_name, pos_param in model.pos_embeds.items():
                if mod_name not in pos_embed_loaded_from_ckpt:
                    num_patches = pos_param.shape[1]
                    embed_dim   = pos_param.shape[2]
                    sinusoid = get_sinusoid_encoding_table(num_patches, embed_dim)
                    pos_param.data.copy_(sinusoid)
                    print(f"pos_embeds.{mod_name}: sinusoidal init ({num_patches} patches, dim={embed_dim})")

    model.to(device)

    model_ema = None
    if args.model_ema:
        # Important to create EMA model after cuda(), DP wrapper, and AMP but before SyncBN and DDP wrapper
        model_ema = ModelEma(model,
                             decay=args.model_ema_decay,
                             device='cpu' if args.model_ema_force_cpu else '',
                             resume='')
        print("Using EMA with decay = %.8f" % args.model_ema_decay)

    # Model summary
    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters()
                       if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params:', n_parameters)

    # Scale the learning rate with respect to batch size
    total_batch_size = args.batch_size * args.update_freq * utils.get_world_size()
    num_training_steps_per_epoch = len(data_loader_train) // args.update_freq
    if num_training_steps_per_epoch == 0:
        raise ValueError(
            f"Training dataloader has no update steps: {len(data_loader_train)} batches "
            f"with batch_size={args.batch_size} and update_freq={args.update_freq}. "
            "Please lower batch_size or increase dataset size."
        )

    args.lr = args.lr * total_batch_size / 256
    args.min_lr = args.min_lr * total_batch_size / 256
    args.warmup_lr = args.warmup_lr * total_batch_size / 256

    print("LR = %.8f" % args.lr)
    print("Batch size = %d" % total_batch_size)
    print("Update frequent = %d" % args.update_freq)
    print("Number of training examples = %d" % len(dataset_train))
    print("Number of training batches = %d" % len(data_loader_train))
    print("Number of training training per epoch = %d" %
          num_training_steps_per_epoch)

    num_layers = model_without_ddp.get_num_layers()
    if args.layer_decay < 1.0:
        assigner = LayerDecayValueAssigner(list(
            args.layer_decay**(num_layers + 1 - i)
            for i in range(num_layers + 2)),
                                           extra_decay=args.extra_decay)
    else:
        assigner = None

    if assigner is not None:
        print("Assigned values = %s" % str(assigner.values))

    # Weight decay
    skip_weight_decay_list = model.no_weight_decay()
    print("Skip weight decay list: ", skip_weight_decay_list)

    # Optimizer parameters
    if args.enable_deepspeed:
        loss_scaler = None
        optimizer_params = get_parameter_groups(
            model, args.weight_decay, skip_weight_decay_list,
            assigner.get_layer_id if assigner is not None else None,
            assigner.get_scale if assigner is not None else None)
        model, optimizer, _, _ = ds_init(
            args=args,
            model=model,
            model_parameters=optimizer_params,
            dist_init_required=not args.distributed,
        )

        print("model.gradient_accumulation_steps() = %d" %
              model.gradient_accumulation_steps())
        assert model.gradient_accumulation_steps() == args.update_freq
    else:
        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[args.gpu], find_unused_parameters=True)
            model_without_ddp = model.module

        optimizer = create_optimizer(args,
                                     model_without_ddp,
                                     skip_list=skip_weight_decay_list,
                                     get_num_layer=assigner.get_layer_id
                                     if assigner is not None else None,
                                     get_layer_scale=assigner.get_scale
                                     if assigner is not None else None)
        loss_scaler = utils.NativeScalerWithGradNormCount()

    # Cosine scheduler for learning rate and weight decay
    print("Use step level LR scheduler!")
    lr_schedule_values = utils.cosine_scheduler(
        base_value=args.lr,
        final_value=args.min_lr,
        epochs=args.epochs,
        niter_per_ep=num_training_steps_per_epoch,
        warmup_epochs=args.warmup_epochs,
        start_warmup_value=args.warmup_lr,
        warmup_steps=args.warmup_steps,
    )
    print("Max LR = %.7f, Min LR = %.7f" %
          (max(lr_schedule_values), min(lr_schedule_values)))
    if args.weight_decay_end is None:
        args.weight_decay_end = args.weight_decay

    wd_schedule_values = utils.cosine_scheduler(base_value=args.weight_decay,
                                                final_value=args.weight_decay_end,
                                                epochs=args.epochs,
                                                niter_per_ep=num_training_steps_per_epoch
                                                )
    print("Max WD = %.7f, Min WD = %.7f" %
          (max(wd_schedule_values), min(wd_schedule_values)))

    # Loss function(s)
    criterions = []
    if len(args.head_losses) != len(args.head_idx):
        raise ValueError(
            f"Mismatch: --head_losses ({len(args.head_losses)}) must match "
            f"--head_idx ({len(args.head_idx)}). "
            f"head_losses: {args.head_losses}, head_idx: {args.head_idx}"
        )
    
    # Create mapping from head_idx to head_name for easier access
    head_idx_to_name = {}
    head_idx_to_weights = {}
    for head_name, mapping_info in dataset_train.heads_mapping.items():
        head_id = mapping_info.get("head_id", 0)
        weight_idx = list(dataset_train.heads_mapping.keys()).index(head_name)
        head_idx_to_name[head_id] = head_name
        head_idx_to_weights[head_id] = dataset_train.pos_class_weights[weight_idx]
    
    for loop_idx, loss_type in enumerate(args.head_losses):
        # Map loop index to actual head index
        actual_head_idx = args.head_idx[loop_idx]
        
        # Verify head index is valid
        if actual_head_idx not in head_idx_to_weights:
            raise ValueError(
                f"Head index {actual_head_idx} not found in dataset heads. "
                f"Available: {list(head_idx_to_weights.keys())}"
            )

        class_weights = head_idx_to_weights[actual_head_idx].to(device)
        if args.no_class_weights:
            class_weights = None
        if args.smoothing > 0. and loss_type == "cross_entropy":
            criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
        elif loss_type == "cross_entropy":
            criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        elif loss_type == "binary_cross_entropy":
            criterion = torch.nn.BCEWithLogitsLoss(reduction="mean", pos_weight=class_weights)

        criterions.append(criterion)
        head_name = head_idx_to_name.get(actual_head_idx, f"head_{actual_head_idx}")
        print(f"head_idx: {actual_head_idx} ({head_name}), criterion = {str(criterion)}")

    # Prepare model for finetuning
    utils.auto_load_model(args=args,
                          model=model,
                          model_without_ddp=model_without_ddp,
                          optimizer=optimizer,
                          loss_scaler=loss_scaler,
                          model_ema=model_ema)
    
    if args.validation_only:
        if data_loader_val is None:
            raise RuntimeError("validation_only requires val.csv but it was not found in anno_path.")
        preds_file = os.path.join(args.output_dir, str(global_rank) + '_val.txt')
        test_stats = final_test(data_loader_val, model, criterions, args.head_loss_weights, args.head_idx, device, preds_file, head_indexes, max_samples=getattr(args, 'max_test_samples', None))
        if args.distributed:
            torch.distributed.barrier()
        return 0

    if args.eval_only:
        if data_loader_test is None:
            raise RuntimeError("eval_only requires test.csv but it was not found in anno_path.")
        global_rank = 0
        preds_file = os.path.join(args.output_dir, str(global_rank) + '_test.txt')
        test_stats = final_test(data_loader_test, model, criterions, args.head_loss_weights, args.head_idx, device, preds_file, head_indexes, max_samples=getattr(args, 'max_test_samples', None))
        if args.distributed:
            torch.distributed.barrier()
        if test_stats is not None and utils.is_main_process():
            print_test_summary(test_stats)
            if log_writer is not None:
                log_writer.flush()
            if args.use_wandb and wandb is not None:
                wandb.log({f"test_{k}": v for k, v in test_stats.items()})
        return 0

    if args.extract_features:
        features_dir = args.features_output or os.path.join(args.output_dir, 'features')
        for split, loader in [('train', data_loader_train), ('val', data_loader_val), ('test', data_loader_test)]:
            if loader is None:
                continue
            split_dir = os.path.join(features_dir, split)
            extract_features(loader, model, device, output_dir=split_dir)
        if args.distributed:
            torch.distributed.barrier()
        return 0

    # StroMAE finetuning
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0
    val_loss_history = []  # for overfitting detection
    _train_dataset = get_dataset_from_loader(data_loader_train)
    _label_mappings = getattr(_train_dataset, 'label_mapping', None)

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        if log_writer is not None:
            log_writer.set_step(epoch * num_training_steps_per_epoch *
                                args.update_freq)
        
        # Training step
        train_stats = train_one_epoch(
            model=model,
            criterions=criterions,
            head_loss_weights=args.head_loss_weights,
            data_loader=data_loader_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            head_idx=args.head_idx,
            loss_scaler=loss_scaler,
            args=args,
            max_norm=args.clip_grad,
            model_ema=model_ema,
            log_writer=log_writer,
            start_steps=epoch * num_training_steps_per_epoch,
            lr_schedule_values=lr_schedule_values,
            wd_schedule_values=wd_schedule_values,
            num_training_steps_per_epoch=num_training_steps_per_epoch,
            update_freq=args.update_freq)
        
        if log_writer is not None and utils.is_main_process():
            log_writer.update(head="train", step=epoch, **{k: v for k, v in train_stats.items()
                                                           if isinstance(v, (int, float))})

        if args.use_wandb and utils.is_main_process():
            wandb.log({
                "epoch": epoch,
                "train_loss": train_stats.get("loss", 0),
            })

        # Model checkpointing
        if args.output_dir and args.save_ckpt:
            if (epoch+1) % args.save_ckpt_freq == 0 or epoch + 1 == args.epochs:
                utils.save_model(args=args,
                                 model=model,
                                 model_without_ddp=model_without_ddp,
                                 optimizer=optimizer,
                                 loss_scaler=loss_scaler,
                                 epoch=epoch,
                                 model_ema=model_ema)
        
        # Validation step after each epoch
        if data_loader_val is not None:
            val_stats, per_class_acc = validation_one_epoch(
                data_loader_val, model, criterions, args.head_loss_weights, args.head_idx, device)

            acc_keys = [k for k in val_stats.keys() if k.endswith('_acc')]
            key_acc = acc_keys[0] if acc_keys else None
            is_best = key_acc is not None and val_stats[key_acc] > max_accuracy

            if is_best:
                max_accuracy = val_stats[key_acc]
                if args.output_dir and args.save_ckpt:
                    utils.save_model(args=args,
                                     model=model,
                                     model_without_ddp=model_without_ddp,
                                     optimizer=optimizer,
                                     loss_scaler=loss_scaler,
                                     epoch="best",
                                     model_ema=model_ema)

            val_loss_history.append(val_stats.get("loss", float("inf")))

            if utils.is_main_process():
                log_per_class = (epoch + 1) % 5 == 0 or (epoch + 1) == args.epochs
                print_epoch_summary(
                    epoch=epoch,
                    total_epochs=args.epochs,
                    train_stats=train_stats,
                    val_stats=val_stats,
                    is_best=is_best,
                    val_loss_history=val_loss_history,
                    per_class_acc=per_class_acc,
                    label_mappings=_label_mappings,
                    log_per_class=log_per_class,
                )

            if log_writer is not None and utils.is_main_process():
                log_writer.update(head="val", step=epoch, **{k: v for k, v in val_stats.items()
                                                             if isinstance(v, (int, float))})

            if args.use_wandb and utils.is_main_process():
                wandb.log({f"val_{k}": v for k, v in val_stats.items()})
                wandb.log({"epoch": epoch, "max_accuracy": max_accuracy})

            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                **{f'val_{k}': v for k, v in val_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters
            }
        else:
            log_stats = {
                **{f'train_{k}': v for k, v in train_stats.items()},
                'epoch': epoch,
                'n_parameters': n_parameters
            }
            if utils.is_main_process():
                print_epoch_summary(
                    epoch=epoch,
                    total_epochs=args.epochs,
                    train_stats=train_stats,
                    val_stats={},
                )
            if args.use_wandb and utils.is_main_process():
                wandb.log({f"train_{k}": v for k, v in train_stats.items()})
                wandb.log({"epoch": epoch})
        
        # Write epoch stats to log file
        if args.output_dir and utils.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"),
                      mode="a",
                      encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    # Model evaluation on test set
    if data_loader_test is not None:
        global_rank = 0
        preds_file = os.path.join(args.output_dir, str(global_rank) + "seed_" + str(args.seed) + '.txt')
        test_stats = final_test(data_loader_test, model, criterions, args.head_loss_weights, args.head_idx, device, preds_file, head_indexes, max_samples=getattr(args, 'max_test_samples', None))
        if args.distributed:
            torch.distributed.barrier()
        if test_stats is not None and utils.is_main_process():
            print_test_summary(test_stats)
            if args.use_wandb:
                wandb.log({f"test_{k}": v for k, v in test_stats.items()})
    else:
        print("No test split found — skipping final evaluation.")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Total process time {}'.format(total_time_str))

    if args.use_wandb and utils.is_main_process():
        wandb.log({"total_time_hours": total_time / 3600})

    return {**dataclasses.asdict(dataset_config), **dataclasses.asdict(training_config)}

def get_args():
    """Parse the CLI: a single ``--config_path`` flag pointing at a YAML/JSON
    file with ``dataset:`` and ``training:`` sections (see
    :class:`~stromae.config.RunConfig`). Every other parameter comes from
    that file or from the dataclass defaults — there is no other CLI flag.
    """
    parser = argparse.ArgumentParser("stroMAE Fine-tuning")
    parser.add_argument('--config_path', required=True, type=str,
                        help='Path to a YAML/JSON file with `dataset:` and `training:` sections')
    args = parser.parse_args()

    run_cfg = RunConfig.from_file(args.config_path)

    return run_cfg.dataset, run_cfg.training

def cli_main():
    """CLI entry point (``python -m stromae.finetuning`` or the
    ``stromae-finetune`` console script)."""
    dataset_config, training_config = get_args()
    print(dataset_config)
    print(training_config)

    # Creates output dir
    if training_config.output_dir:
        Path(training_config.output_dir).mkdir(parents=True, exist_ok=True)

    main(dataset_config=dataset_config, training_config=training_config)


if __name__ == '__main__':
    cli_main()
