"""Train CoordFormer on MaSS13K, DIS5K or KPIs (paper Sec. 4, Tables 1a/1b/1c).

    torchrun --nproc_per_node 4 tools/train.py --cfg configs/mass13k_coordformer_s.yaml

One script for the three datasets:
AdamW 1e-4 (no weight decay on 1-D params), linear warm-up over 10 epochs then poly decay (power 0.9) per iteration,
bf16 autocast + GradScaler, 16384 random queries per image, 2 CE + 5 Dice + 5 BCE, DDP over 4 GPUs x batch 4.
Every EVAL_INTERVAL epochs the model is validated and the best checkpoint is kept:
  MaSS13K  mBIoU on val (SEFI)        DIS5K  mBIoU on DIS-VD (SEFI)        KPIs  mean Dice on the val crops (dense)
TRAIN.EPOCHS is the maximum number of epochs (the paper run on MaSS13K went to ~170); SCHEDULER.MAX_EPOCHS (1000) is the
horizon of the poly LR decay, cut short at TRAIN.EPOCHS, as in the runs behind the paper. TRAIN.EARLY_STOP_PATIENCE
stops earlier, after that many validations without improvement (0 = off).

* validation scores every image exactly once, whatever the number of GPUs;
* resuming continues after the last completed epoch; --resume auto picks the last one;
* MODEL.COMPILE / --compile: torch.compile of the training (and validation) forward (see configs/*_compile.yaml).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coordformer.datasets import build_dataset                                              # noqa: E402
from coordformer.engine import evaluate_dis5k, evaluate_kpis_crops, evaluate_mass13k, format_table   # noqa: E402
from coordformer.losses import CoordFormerLoss                                              # noqa: E402
from coordformer.models import build_model, load_checkpoint                                 # noqa: E402
from coordformer.optim import get_optimizer, get_scheduler                                  # noqa: E402
from coordformer.utils import (FirstN, ShardSampler, cleanup_ddp, disable_transparent_hugepages, fix_seeds,  # noqa
                               get_logger, get_world_size, is_main, load_config, setup_cudnn, setup_ddp)

SELECTION = {'MaSS13K': 'mBIoU', 'DIS5K': 'mBIoU', 'KPIs': 'mDice'}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--cfg', required=True)
    p.add_argument('--resume', default='', help="a *_checkpoint.pth, or 'auto' for the last one in the run folder")
    p.add_argument('--compile', action='store_true', help='force MODEL.COMPILE on')
    p.add_argument('--save-dir', default=None, help='override SAVE_DIR')
    # quick checks
    p.add_argument('--epochs', type=int, default=None, help='stop after this many more epochs (quick checks; the LR schedule is unchanged)')
    p.add_argument('--max-iters', type=int, default=None, help='cap the iterations per epoch')
    p.add_argument('--val-limit', type=int, default=None, help='validate on the first N items only')
    p.add_argument('--no-val', action='store_true')
    return p.parse_args()


def validate(model, loader, name, device, amp):
    if name == 'MaSS13K':
        return evaluate_mass13k(model, loader, device, mode='sefi', amp=amp)
    if name == 'DIS5K':
        return evaluate_dis5k(model, loader, device, mode='sefi', amp=amp)
    return evaluate_kpis_crops(model, loader, device, amp=amp)


def save(path, obj):
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    args = parse_args()
    cfg = load_config(args.cfg)
    disable_transparent_hugepages()
    fix_seeds(cfg.get('SEED', 3407))
    setup_cudnn()
    gpu = setup_ddp()
    device = torch.device('cuda', gpu)
    world = get_world_size()
    ddp = torch.distributed.is_initialized()

    tcfg, ecfg, mcfg, dcfg = cfg['TRAIN'], cfg['EVAL'], cfg['MODEL'], cfg['DATASET']
    ocfg, scfg = cfg['OPTIMIZER'], cfg['SCHEDULER']
    name = dcfg['NAME']
    prefix = f"CoordFormer-{mcfg.get('VARIANT', 'S')}_{name}"
    save_dir = Path(args.save_dir or cfg['SAVE_DIR'], prefix)
    if args.resume and args.resume != 'auto':
        save_dir = Path(args.resume).resolve().parent
    os.makedirs(save_dir, exist_ok=True)
    logger = get_logger(save_dir / f"train_{time.strftime('%Y_%m_%d_%H_%M_%S', time.gmtime())}.log" if is_main()
                        else None)

    # ---------------------------------------------------------------- data
    train_kw, val_kw = {}, {}
    if name == 'KPIs':
        train_kw = {'worker_seeding': dcfg.get('WORKER_SEEDING', False)}
        val_kw = {'full_wsi': ecfg.get('FULL_WSI', False)}
    trainset = build_dataset(cfg, 'train', **train_kw)
    valset = build_dataset(cfg, 'val', **val_kw)
    if args.val_limit:
        valset = FirstN(valset, args.val_limit)
    sampler = DistributedSampler(trainset, world, torch.distributed.get_rank(), shuffle=True) if ddp \
        else RandomSampler(trainset)
    workers = tcfg.get('NUM_WORKERS', 8)
    trainloader = DataLoader(trainset, batch_size=tcfg['BATCH_SIZE'], num_workers=workers, drop_last=True,
                             pin_memory=name == 'KPIs', sampler=sampler, persistent_workers=workers > 0)
    valloader = DataLoader(valset, batch_size=1, num_workers=ecfg.get('NUM_WORKERS', 8), pin_memory=name == 'KPIs',
                           sampler=ShardSampler(valset))
    iters_per_epoch = len(trainset) // tcfg['BATCH_SIZE'] // world
    run_iters = min(iters_per_epoch, args.max_iters) if args.max_iters else iters_per_epoch

    # ---------------------------------------------------------------- model / optimisation
    resume = args.resume
    if resume == 'auto':
        resume = str(save_dir / f"{prefix}_last_checkpoint.pth")
        resume = resume if os.path.isfile(resume) else ''
    model = build_model(mcfg, trainset.n_classes, pretrained_encoder=None if resume else mcfg.get('PRETRAINED',
                                                                                                    'default'))
    ckpt = None
    if resume:
        ckpt = torch.load(resume, map_location='cpu')
        logger.info(f"resume <- {resume}: {model.load_state_dict(ckpt['model_state_dict'])}")
    elif mcfg.get('INIT_CHECKPOINT'):
        logger.info(f"init <- {mcfg['INIT_CHECKPOINT']}: {load_checkpoint(model, mcfg['INIT_CHECKPOINT'])}")
    model = model.to(device)
    loss_fn = CoordFormerLoss(trainset.n_classes, ignore_index=255)
    optimizer = get_optimizer(model, ocfg['NAME'], ocfg['LR'], ocfg['WEIGHT_DECAY'])
    epochs = tcfg['EPOCHS']                               # epochs trained
    sched_epochs = scfg.get('MAX_EPOCHS', epochs)         # horizon of the LR decay (paper runs: 1000)
    scheduler = get_scheduler(scfg['NAME'], optimizer, int((sched_epochs + 1) * iters_per_epoch), scfg['POWER'],
                              iters_per_epoch * scfg['WARMUP'], scfg['WARMUP_RATIO'])
    use_compile = args.compile or mcfg.get('COMPILE', False)
    if use_compile:
        # the first validation turns TF32 on (coordformer/engine.py), which would recompile the training graph once more
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model.compile_forward(training=True, inference=mcfg.get('COMPILE_EVAL', True))
    raw_model = model
    if ddp:
        model = DDP(model, device_ids=[gpu], output_device=gpu, find_unused_parameters=False)
    scaler = GradScaler('cuda', enabled=tcfg['AMP'])

    start_epoch, best, best_epoch, bad_evals = 0, -math.inf, 0, 0
    if ckpt is not None:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        if 'scaler_state_dict' in ckpt:
            scaler.load_state_dict(ckpt['scaler_state_dict'])
        start_epoch = ckpt['epoch']
        best, best_epoch, bad_evals = ckpt.get('best', -math.inf), ckpt.get('best_epoch', 0), ckpt.get('bad_evals', 0)
    end_epoch = min(epochs, start_epoch + args.epochs) if args.epochs else epochs

    writer = SummaryWriter(str(save_dir)) if is_main() else None
    if is_main():
        n_params = sum(p.numel() for p in raw_model.parameters())
        logger.info(f"{prefix}: {n_params / 1e6:.2f} M parameters, {len(trainset)} train / {len(valset)} val items, "
                    f"{iters_per_epoch} it/epoch on {world} GPU(s), compile={use_compile}")
        logger.info(json.dumps(cfg))
    metric = SELECTION[name]
    patience = tcfg.get('EARLY_STOP_PATIENCE', 0)

    def checkpoint(epoch, train_loss):
        return {'epoch': epoch, 'model_state_dict': raw_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(), 'loss': train_loss, 'best': best, 'best_epoch': best_epoch,
                'bad_evals': bad_evals, 'metric': metric}

    # ---------------------------------------------------------------- loop
    t_start = time.time()
    for epoch in range(start_epoch, end_epoch):
        model.train()
        if ddp:
            sampler.set_epoch(epoch)
        train_loss, t0 = 0.0, time.time()
        for it, (sample, lbl, _, coords_norm, patches) in enumerate(trainloader):
            if it >= run_iters:
                break
            optimizer.zero_grad(set_to_none=True)
            sample = [x.to(device, non_blocking=True) for x in sample]
            coords_norm = coords_norm.to(device, non_blocking=True)
            patches = patches.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            with autocast('cuda', enabled=tcfg['AMP'], dtype=torch.bfloat16):
                logits = model(sample, coords_norm, patches)
                loss = loss_fn(logits, lbl)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_loss += loss.item()
            if is_main() and (it % 50 == 0 or it == run_iters - 1):
                lr = max(sum(scheduler.get_last_lr()) / len(scheduler.get_last_lr()), 1e-8)
                writer.add_scalar('Learning Rate', lr, epoch * iters_per_epoch + it)
                logger.info(f"Epoch [{epoch + 1}/{epochs}] Iter [{it + 1}/{run_iters}] LR {lr:.8f} "
                            f"Loss {train_loss / (it + 1):.6f} ({(time.time() - t0) / (it + 1):.2f} s/it)")
        train_loss /= max(min(it + 1, run_iters), 1)
        if is_main():
            writer.add_scalar('train/loss', train_loss, epoch)
            writer.add_scalar('train/peak_mem_GiB', torch.cuda.max_memory_allocated() / 2 ** 30, epoch)

        stop = False
        if not args.no_val and (((epoch + 1) % tcfg['EVAL_INTERVAL'] == 0 and epoch + 1 > tcfg.get('EVAL_START', 0))
                                or epoch + 1 == epochs):
            res = validate(model, valloader, name, device, tcfg['AMP'])
            score = res[metric]
            improved = score > best
            if improved:
                best, best_epoch, bad_evals = score, epoch + 1, 0
                if is_main():      # overwritten in place; the epoch and score are stored inside and in the log
                    save(save_dir / f"{prefix}_best.pth", raw_model.state_dict())
                    save(save_dir / f"{prefix}_best_checkpoint.pth", checkpoint(epoch + 1, train_loss))
            else:
                bad_evals += 1
            if is_main():
                for k, v in res.items():
                    if isinstance(v, (int, float)):
                        writer.add_scalar(f'val/{k}', v, epoch)
                if name != 'KPIs':
                    logger.info('\n' + format_table(res))
                logger.info(f"Epoch {epoch + 1}: {metric} {score:.4f} (best {best:.4f} at epoch {best_epoch})")
            stop = patience > 0 and bad_evals >= patience
        if is_main():
            save(save_dir / f"{prefix}_last_checkpoint.pth", checkpoint(epoch + 1, train_loss))
            logger.info(f"Epoch {epoch + 1} done in {(time.time() - t0) / 60:.1f} min")
        if stop:
            if is_main():
                logger.info(f"early stop: {patience} validations without improvement")
            break

    if is_main():
        logger.info(f"best {metric} {best:.4f} at epoch {best_epoch}; "
                    f"total {time.strftime('%H:%M:%S', time.gmtime(time.time() - t_start))}")
        writer.close()
    cleanup_ddp()


if __name__ == '__main__':
    main()
