#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

from mask_dataloader import BinaryMaskWindowDataset, get_person_splits
from mask_dataset import CachedMaskWindowDataset
from models import build_model, count_params

SCRIPT_DIR = Path(__file__).resolve().parent
STUB = SCRIPT_DIR / "data" / "masks_stub"
NUM_CLASSES = 17


def ensure_stub() -> None:
    if STUB.exists() and any(STUB.iterdir()):
        return
    import check_dataloader

    check_dataloader.build_stub_meta()


def class_weights(labels: np.ndarray) -> torch.Tensor:
    c = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    c[c == 0] = 1.0
    return torch.tensor(c.sum() / (len(c) * c), dtype=torch.float32)


def collect_labels(ds: CachedMaskWindowDataset) -> tuple[np.ndarray, np.ndarray]:
    persons, labels = [], []
    for folder, _, lbl in ds.samples:
        persons.append(BinaryMaskWindowDataset.extract_person_id(folder))
        labels.append(lbl)
    return np.array(persons), np.array(labels)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    sched,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best: dict,
    tr_l: list[float],
    va_l: list[float],
    run_args: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": sched.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
        "best_val_acc": best["acc"],
        "best_preds": best.get("preds", []),
        "best_tgts": best.get("tgts", []),
        "train_losses": tr_l,
        "val_losses": va_l,
        "run_args": run_args,
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    sched,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> tuple[int, list[float], list[float], dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    opt.load_state_dict(ckpt["optimizer_state_dict"])
    sched.load_state_dict(ckpt["scheduler_state_dict"])
    if ckpt.get("scaler_state_dict") and scaler.is_enabled():
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    best = {
        "acc": float(ckpt.get("best_val_acc", -1)),
        "state": {k: v.cpu().clone() for k, v in model.state_dict().items()},
        "preds": ckpt.get("best_preds", []),
        "tgts": ckpt.get("best_tgts", []),
    }
    start = int(ckpt["epoch"]) + 1
    return start, ckpt.get("train_losses", []), ckpt.get("val_losses", []), best


def train_epochs(
    model,
    train_loader,
    val_loader,
    device,
    epochs,
    lr,
    weights,
    amp,
    ckpt_dir: Path | None = None,
    resume: Path | None = None,
    run_args: dict | None = None,
):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(weight=weights)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    tr_l, va_l = [], []
    best = {"acc": -1.0, "state": None, "preds": [], "tgts": []}
    start_ep = 0
    run_args = run_args or {}

    if resume is not None and resume.is_file():
        start_ep, tr_l, va_l, best = load_checkpoint(resume, model, opt, sched, scaler, device)
        print(f"Wznowiono z {resume} od epoki {start_ep + 1}/{epochs}", flush=True)

    for ep in range(start_ep, epochs):
        model.train()
        run = 0.0
        t0 = time.perf_counter()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=amp):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item() * len(yb)
        sched.step()
        tr_l.append(run / len(train_loader.dataset))

        model.eval()
        vl, preds, tgts = 0.0, [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vl += crit(logits, yb).item() * len(yb)
                preds.extend(logits.argmax(1).cpu().tolist())
                tgts.extend(yb.cpu().tolist())
        va_l.append(vl / len(val_loader.dataset))
        acc = accuracy_score(tgts, preds)
        if acc >= best["acc"]:
            best.update(
                acc=acc,
                state={k: v.cpu().clone() for k, v in model.state_dict().items()},
                preds=preds,
                tgts=tgts,
            )
        epoch_time = time.perf_counter() - t0
        print(f"ep {ep+1}/{epochs} val_acc={acc:.3f} time={epoch_time:.1f}s", flush=True)

        if ckpt_dir is not None:
            ep_path = ckpt_dir / f"epoch_{ep + 1:03d}.pt"
            save_checkpoint(ep_path, model, opt, sched, scaler, ep, best, tr_l, va_l, run_args)
            save_checkpoint(ckpt_dir / "latest.pt", model, opt, sched, scaler, ep, best, tr_l, va_l, run_args)
            if acc >= best["acc"]:
                save_checkpoint(ckpt_dir / "best.pt", model, opt, sched, scaler, ep, best, tr_l, va_l, run_args)
            meta = {
                "last_epoch": ep + 1,
                "total_epochs": epochs,
                "best_val_acc": best["acc"],
                "train_losses": tr_l,
                "val_losses": va_l,
            }
            (ckpt_dir / "training_state.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if best["state"]:
        model.load_state_dict(best["state"])
    metrics = {
        "accuracy": float(accuracy_score(best["tgts"], best["preds"])),
        "macro_f1": float(f1_score(best["tgts"], best["preds"], average="macro", zero_division=0)),
        "macro_f1_no_bg": float(
            f1_score(
                [t for t, p in zip(best["tgts"], best["preds"]) if t > 0],
                [p for t, p in zip(best["tgts"], best["preds"]) if t > 0],
                average="macro",
                zero_division=0,
            )
            if any(t > 0 for t in best["tgts"])
            else 0.0
        ),
        "report": classification_report(best["tgts"], best["preds"], zero_division=0),
        "confusion": confusion_matrix(best["tgts"], best["preds"]).tolist(),
        "epoch_time_sec": epoch_time,
        "params": count_params(model),
    }
    return tr_l, va_l, metrics


def split_persons(seed: int = 42, val_frac: float = 0.1):
    ensure_stub()
    train_p, test_p = get_person_splits(str(STUB), test_ratio=0.2, seed=seed)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(train_p).tolist()
    n_val = max(1, int(round(len(train_p) * val_frac)))
    val_p = sorted(shuffled[:n_val])
    fit_p = sorted(shuffled[n_val:])
    return fit_p, val_p, test_p


def loaders(fit_p, val_p, test_p, batch, window, overlap_train, overlap_eval, workers):
    train_ds = CachedMaskWindowDataset(
        person_ids=fit_p, window_size=window, overlap=overlap_train, augment=True
    )
    val_ds = CachedMaskWindowDataset(person_ids=val_p, window_size=window, overlap=overlap_eval)
    test_ds = CachedMaskWindowDataset(person_ids=test_p, window_size=window, overlap=overlap_eval)
    pin = torch.cuda.is_available()
    kw = dict(num_workers=workers, pin_memory=pin, persistent_workers=workers > 0)
    return (
        DataLoader(train_ds, batch_size=batch, shuffle=True, **kw),
        DataLoader(val_ds, batch_size=batch, shuffle=False, **kw),
        DataLoader(test_ds, batch_size=batch, shuffle=False, **kw),
        test_ds,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["c3d", "cnnlstm", "cnntransformer"], default="c3d")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--window", type=int, default=11)
    p.add_argument("--overlap-train", type=float, default=0.75)
    p.add_argument("--overlap-eval", type=float, default=0.5)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--cv", action="store_true")
    p.add_argument(
        "--resume",
        default="",
        help="ścieżka do checkpointu lub 'auto' (models/checkpoints/<model>/latest.pt)",
    )
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    out = SCRIPT_DIR / "results" / args.model
    out.mkdir(parents=True, exist_ok=True)
    (SCRIPT_DIR / "models").mkdir(exist_ok=True)

    if args.cv:
        full = CachedMaskWindowDataset(window_size=args.window, overlap=args.overlap_eval)
        persons, labels = collect_labels(full)
        gkf = GroupKFold(n_splits=5)
        scores = []
        for fold, (tr, te) in enumerate(gkf.split(np.zeros(len(labels)), labels, groups=persons)):
            fit_p = sorted(set(persons[tr]))
            test_p = sorted(set(persons[te]))
            val_p = [fit_p.pop()] if len(fit_p) > 1 else fit_p
            fit_p = sorted(fit_p)
            tr_ld, va_ld, te_ld, _ = loaders(
                fit_p, val_p, test_p, args.batch_size, args.window, args.overlap_train, args.overlap_eval, args.workers
            )
            model = build_model(args.model).to(device)
            w = class_weights(np.array([yb.item() for _, yb in tr_ld.dataset])).to(device)
            _, _, m = train_epochs(model, tr_ld, te_ld, device, args.epochs, args.lr, w, amp)
            scores.append(m["macro_f1"])
            print(f"CV fold {fold} macro_f1={m['macro_f1']:.3f}")
        summary = {"fold_macro_f1": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores))}
        (out / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return

    fit_p, val_p, test_p = split_persons()
    tr_ld, va_ld, te_ld, test_ds = loaders(
        fit_p, val_p, test_p, args.batch_size, args.window, args.overlap_train, args.overlap_eval, args.workers
    )
    train_labels = np.array([s[2] for s in tr_ld.dataset.samples])
    w = class_weights(train_labels).to(device)
    model = build_model(args.model).to(device)
    ckpt_dir = SCRIPT_DIR / "models" / "checkpoints" / args.model
    resume_path = None
    if args.resume == "auto":
        resume_path = ckpt_dir / "latest.pt"
    elif args.resume:
        resume_path = Path(args.resume)
    run_args = vars(args)
    tr_l, va_l, metrics = train_epochs(
        model,
        tr_ld,
        va_ld,
        device,
        args.epochs,
        args.lr,
        w,
        amp,
        ckpt_dir=ckpt_dir,
        resume=resume_path,
        run_args=run_args,
    )
    torch.save(model.state_dict(), SCRIPT_DIR / "models" / f"{args.model}_best.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plt.figure()
    plt.plot(tr_l, label="train")
    plt.plot(va_l, label="val")
    plt.legend()
    plt.savefig(out / "learning_curve.png", dpi=150)
    plt.close()
    cm = np.array(metrics["confusion"])
    plt.figure(figsize=(9, 9))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.savefig(out / "confusion.png", dpi=150)
    plt.close()

    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for xb, yb in te_ld:
            xb = xb.to(device)
            preds.extend(model(xb).argmax(1).cpu().tolist())
            tgts.extend(yb.tolist())
    test_metrics = {
        "accuracy": accuracy_score(tgts, preds),
        "macro_f1": f1_score(tgts, preds, average="macro", zero_division=0),
    }
    (out / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    print(test_metrics)


if __name__ == "__main__":
    main()