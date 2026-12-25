from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from geocell.data import DSB2018Dataset
from geocell.initial_loss import OffsetLoss
from geocell.model import OffsetFieldModel
from geocell.utils import device_from_arg, load_config, seed_everything


def epoch_loop(model, loader, criterion, device, optimizer=None, amp=True) -> dict:
    training = optimizer is not None
    model.train(training)
    totals = {k: 0.0 for k in ("total", "offset", "centroid", "magnitude", "outside")}
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    for batch in tqdm(loader, leave=False):
        image = batch["image"].to(device, non_blocking=True)
        target = batch["offset"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type,
                                                               enabled=amp and device.type == "cuda"):
            prediction = model(image)
            loss, stats = criterion(prediction, target, mask)
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        for key in totals:
            totals[key] += float(stats[key])
    return {key: value / max(len(loader), 1) for key, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_initial.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    cfg = load_config(Path(__file__).parent / args.config)
    seed_everything(cfg["seed"])
    device = device_from_arg(args.device)
    output = Path(cfg["output_dir"]); (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    train_ds = DSB2018Dataset(cfg["data_root"], cfg["split_file"], "train", cfg["tile_size"], True,
                              cfg.get("train_crops_per_image", 1))
    val_ds = DSB2018Dataset(cfg["data_root"], cfg["split_file"], "val", cfg["tile_size"], False)
    loader_args = dict(batch_size=cfg["batch_size"], num_workers=cfg["num_workers"],
                       pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    model = OffsetFieldModel(cfg["input_channels"], cfg["feature_size"], cfg["max_offset"]).to(device)
    criterion = OffsetLoss(cfg["loss_weights"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, factor=0.5)
    start, best, stale = 1, float("inf"), 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
        start, best = checkpoint["epoch"] + 1, checkpoint["best_val"]
    metrics_path = output / "training_metrics.csv"
    if not metrics_path.exists():
        with metrics_path.open("w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "lr"])
    for epoch in range(start, cfg["epochs"] + 1):
        train = epoch_loop(model, train_loader, criterion, device, optimizer, cfg["amp"])
        val = epoch_loop(model, val_loader, criterion, device, None, cfg["amp"])
        scheduler.step(val["total"])
        with metrics_path.open("a", newline="") as f:
            csv.writer(f).writerow([epoch, train["total"], val["total"], optimizer.param_groups[0]["lr"]])
        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "best_val": min(best, val["total"]), "config": cfg}
        torch.save(state, output / "checkpoints" / "last.pt")
        if val["total"] < best:
            best, stale = val["total"], 0
            torch.save(state, output / "checkpoints" / "best.pt")
        else:
            stale += 1
        print(f"epoch={epoch:03d} train={train['total']:.5f} val={val['total']:.5f} best={best:.5f}")
        if stale >= cfg["early_stopping_patience"]:
            break


if __name__ == "__main__":
    main()
