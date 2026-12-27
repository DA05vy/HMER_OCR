"""Huấn luyện CRNN (CNN + BiLSTM) với hàm mất mát CTC.

Ví dụ:
    # Chạy thử ngay với ký hiệu vẽ bằng font viết tay của Windows (không cần tải dữ liệu)
    python train.py --source font --epochs 10 --train-size 8000

    # Ký hiệu viết tay thật từ bộ Kaggle Handwritten Math Symbols
    python train.py --source kaggle --kaggle-root data/kaggle --epochs 40

    # Dữ liệu ảnh biểu thức có file nhãn (ảnh tự sinh, CROHME đã render...)
    python train.py --source labels --train-labels data/synth_train/labels.txt \
                    --val-labels data/synth_val/labels.txt

    # Dùng BiLSTM tự cài đặt (chậm hơn, phục vụ minh họa "from scratch")
    python train.py --source font --rnn-impl scratch
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from hmer.config import ModelConfig
from hmer.data import (
    ExpressionGenerator,
    LabeledImageDataset,
    SyntheticExpressionDataset,
    build_symbol_source,
    ctc_collate,
)
from hmer.decoding import greedy_decode
from hmer.metrics import character_error_rate, expression_accuracy
from hmer.models import CRNN
from hmer.utils import resolve_device, set_seed, use_utf8_console
from hmer.vocab import VIRTUAL_TOKENS, Vocab


def parse_args():
    p = argparse.ArgumentParser(description="Huấn luyện CRNN + CTC nhận dạng biểu thức toán viết tay")
    g = p.add_argument_group("Dữ liệu")
    g.add_argument("--source", choices=["font", "kaggle", "mixed", "labels"], default="font")
    g.add_argument("--kaggle-root", default="data/kaggle")
    g.add_argument("--max-per-class", type=int, default=2000, help="Số ảnh tối đa mỗi ký hiệu (Kaggle)")
    g.add_argument("--mix-font-ratio", type=float, default=0.15, help="Tỉ lệ ký hiệu font khi dùng --source mixed")
    g.add_argument("--train-labels", help="File nhãn tập huấn luyện (khi --source labels)")
    g.add_argument("--val-labels", help="File nhãn tập kiểm định (khi --source labels)")
    g.add_argument("--images-root", help="Thư mục gốc chứa ảnh (mặc định: thư mục của file nhãn)")
    g.add_argument("--train-size", type=int, default=20000, help="Số mẫu tổng hợp mỗi epoch")
    g.add_argument("--val-size", type=int, default=1000)

    g = p.add_argument_group("Mô hình")
    g.add_argument("--img-height", type=int, default=64)
    g.add_argument("--cnn-out", type=int, default=512)
    g.add_argument("--rnn-hidden", type=int, default=256)
    g.add_argument("--rnn-impl", choices=["torch", "scratch"], default="torch")
    g.add_argument("--dropout", type=float, default=0.2)

    g = p.add_argument_group("Huấn luyện")
    g.add_argument("--epochs", type=int, default=30)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--grad-clip", type=float, default=5.0)
    g.add_argument("--num-workers", type=int, default=0)
    g.add_argument("--device", default="auto")
    g.add_argument("--no-amp", action="store_true", help="Tắt mixed precision trên GPU")
    g.add_argument("--save-dir", default="checkpoints")
    g.add_argument("--resume", help="Tiếp tục từ checkpoint (nạp cả model, optimizer và scheduler)")
    g.add_argument("--init-from", help="Nạp trọng số mô hình (.pt) để fine-tune với lịch LR mới")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--log-every", type=int, default=50)
    return p.parse_args()


def build_datasets(args, vocab: Vocab):
    if args.source == "labels":
        if not args.train_labels or not args.val_labels:
            raise SystemExit("--source labels cần --train-labels và --val-labels")
        train_ds = LabeledImageDataset(args.train_labels, vocab, args.img_height, args.images_root)
        val_ds = LabeledImageDataset(args.val_labels, vocab, args.img_height, args.images_root)
        return train_ds, val_ds

    wanted = set(vocab.symbols) - VIRTUAL_TOKENS
    train_src = build_symbol_source(args.source, args.kaggle_root, args.max_per_class, wanted,
                                    split="train", seed=args.seed, font_ratio=args.mix_font_ratio)
    # Với Kaggle / Mixed: tập val dùng 100% ảnh viết tay thật Kaggle tách riêng, mô hình chưa thấy khi huấn luyện
    val_src = (build_symbol_source("kaggle", args.kaggle_root, args.max_per_class, wanted,
                                   split="val", seed=args.seed)
               if args.source in ("kaggle", "mixed") else train_src)

    missing = wanted - train_src.tokens
    if missing:
        print(f"[!] Không có ảnh mẫu cho các ký hiệu: {sorted(missing)} -> sẽ không xuất hiện khi huấn luyện")
    train_gen = ExpressionGenerator(train_src.tokens)
    val_gen = ExpressionGenerator(train_src.tokens & val_src.tokens)
    train_ds = SyntheticExpressionDataset(train_src, vocab, args.train_size, args.img_height,
                                          generator=train_gen, augment=True, deterministic=False)
    val_ds = SyntheticExpressionDataset(val_src, vocab, args.val_size, args.img_height,
                                        generator=val_gen, augment=True, deterministic=True,
                                        seed=args.seed + 1)
    return train_ds, val_ds


def make_grad_scaler(device: torch.device, enabled: bool):
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, args, epoch):
    model.train()
    amp = scaler.is_enabled()
    total_loss, n_batches, t0 = 0.0, 0, time.time()
    for step, batch in enumerate(loader, 1):
        images = batch["images"].to(device, non_blocking=True)
        widths = batch["widths"].to(device)
        targets = batch["targets"].to(device)
        target_lengths = batch["target_lengths"].to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            log_probs, out_lengths = model(images, widths)
        # CTC tính bằng float32 cho ổn định số học
        loss = criterion(log_probs.float(), targets, out_lengths, target_lengths)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # AMP bỏ qua optimizer.step() khi gradient tràn số (scale bị giảm) -> khi đó không bước scheduler
        if scaler.get_scale() >= scale_before:
            scheduler.step()

        total_loss += loss.item()
        n_batches += 1
        if step % args.log_every == 0:
            print(f"  epoch {epoch} | step {step}/{len(loader)} | loss {total_loss / n_batches:.4f} "
                  f"| lr {scheduler.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s")
    return total_loss / max(1, n_batches)


@torch.no_grad()
def evaluate(model, loader, criterion, vocab: Vocab, device):
    model.eval()
    total_loss, n_batches = 0.0, 0
    preds, gts = [], []
    for batch in loader:
        images = batch["images"].to(device)
        widths = batch["widths"].to(device)
        log_probs, out_lengths = model(images, widths)
        loss = criterion(log_probs, batch["targets"].to(device), out_lengths,
                         batch["target_lengths"].to(device))
        total_loss += loss.item()
        n_batches += 1
        for ids, text in zip(greedy_decode(log_probs, out_lengths, vocab.blank_id), batch["texts"]):
            preds.append(vocab.decode(ids))
            gts.append(text.split())
    return {
        "val_loss": total_loss / max(1, n_batches),
        "cer": character_error_rate(preds, gts),
        "exp_rate": expression_accuracy(preds, gts),
        "samples": list(zip(gts[:5], preds[:5])),
    }


def save_checkpoint(path: Path, model, optimizer, scheduler, vocab, epoch, metrics):
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model.config.to_dict(),
            "vocab": vocab.symbols,
            "epoch": epoch,
            "metrics": metrics,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        },
        path,
    )


def main():
    use_utf8_console()
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    vocab = Vocab()
    print(f"Thiết bị: {device} | Từ vựng: {len(vocab)} lớp (gồm blank)")

    train_ds, val_ds = build_datasets(args, vocab)
    loader_kw = dict(batch_size=args.batch_size, collate_fn=ctc_collate, num_workers=args.num_workers,
                     pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    cfg = ModelConfig(num_classes=len(vocab), img_height=args.img_height, cnn_out=args.cnn_out,
                      rnn_hidden=args.rnn_hidden, rnn_impl=args.rnn_impl, dropout=args.dropout)
    model = CRNN.from_config(cfg).to(device)
    print(f"CRNN: {model.num_parameters() / 1e6:.2f}M tham số | BiLSTM impl = {args.rnn_impl}")

    criterion = nn.CTCLoss(blank=vocab.blank_id, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.15
    )
    scaler = make_grad_scaler(device, enabled=(device.type == "cuda" and not args.no_amp))

    start_epoch, best_cer = 1, float("inf")
    if args.resume and args.init_from:
        raise SystemExit("Không dùng đồng thời --resume và --init-from")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_cer = ckpt.get("metrics", {}).get("best_cer", best_cer)
        print(f"Tiếp tục từ epoch {start_epoch}")
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        old_syms = ckpt.get("vocab")
        if not old_syms or old_syms == vocab.symbols:
            model.load_state_dict(ckpt["model_state"])
            print(f"Fine-tune từ trọng số: {args.init_from} (lr={args.lr}, epochs={args.epochs})")
        else:
            # Cho phép mở rộng từ vựng (ví dụ 33 lớp -> 35 lớp khi thêm ',', '!'):
            # chép toàn bộ CNN + BiLSTM và các hàng trọng số của các ký hiệu cũ sang lớp đầu ra mới
            old_vocab = Vocab(old_syms)
            src_state = ckpt["model_state"]
            dst_state = model.state_dict()
            copied = 0
            for k, v in src_state.items():
                if k in dst_state and dst_state[k].shape == v.shape:
                    dst_state[k].copy_(v)
                    copied += 1
            for param_name in ("rnn2.linear.weight", "rnn2.linear.bias"):
                if param_name in src_state and param_name in dst_state:
                    dst_state[param_name][vocab.blank_id].copy_(src_state[param_name][old_vocab.blank_id])
                    for sym in old_vocab.symbols:
                        if sym in vocab:
                            dst_state[param_name][vocab.stoi[sym]].copy_(src_state[param_name][old_vocab.stoi[sym]])
            model.load_state_dict(dst_state)
            added = [s for s in vocab.symbols if s not in old_vocab.stoi]
            print(
                f"Mở rộng & fine-tune từ {args.init_from} ({len(old_vocab)} -> {len(vocab)} lớp, "
                f"thêm mới: {added}, đã chép {copied} tensor khớp kích thước)"
            )

    history_path = save_dir / "history.csv"
    if not args.resume and history_path.exists():
        history_path.unlink()
    with open(save_dir / "train_args.json", "w", encoding="utf-8") as fh:
        json.dump(vars(args), fh, indent=2, ensure_ascii=False)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler,
                                     device, args, epoch)
        ev = evaluate(model, val_loader, criterion, vocab, device)
        best_cer = min(best_cer, ev["cer"])
        metrics = {"train_loss": train_loss, "val_loss": ev["val_loss"], "cer": ev["cer"],
                   "exp_rate": ev["exp_rate"], "best_cer": best_cer}

        print(f"Epoch {epoch}/{args.epochs} | train_loss {train_loss:.4f} | val_loss {ev['val_loss']:.4f} "
              f"| CER {ev['cer']:.4f} | ExpRate {ev['exp_rate']:.2%} | {time.time() - t0:.0f}s")
        for gt, pred in ev["samples"][:3]:
            mark = "✓" if gt == pred else "✗"
            print(f"    {mark} GT: {' '.join(gt):<28} PRED: {' '.join(pred)}")

        save_checkpoint(save_dir / "last.pt", model, optimizer, scheduler, vocab, epoch, metrics)
        if ev["cer"] <= best_cer:
            save_checkpoint(save_dir / "best.pt", model, optimizer, scheduler, vocab, epoch, metrics)
            print(f"    -> Lưu best.pt (CER {ev['cer']:.4f})")

        new_file = not history_path.exists()
        with open(history_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["epoch", *metrics.keys()])
            if new_file:
                writer.writeheader()
            writer.writerow({"epoch": epoch, **metrics})


if __name__ == "__main__":
    main()
