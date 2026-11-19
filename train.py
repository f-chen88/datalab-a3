import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from attacks.msd import msd_attack
from attacks.pgd import pgd_attack
from evaluate import evaluate_clean, evaluate_pgd
from model import Net


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _attack(model, x, y, cfg, trace=False):
    if cfg.method == "natural":
        return x, None
    if cfg.method.startswith("pgd_"):
        norm = "linf" if cfg.method == "pgd_linf" else "l2"
        eps = cfg.eps_inf if norm == "linf" else cfg.eps_l2
        alpha = cfg.alpha_inf if norm == "linf" else cfg.alpha_l2
        return pgd_attack(model, x, y, norm, eps, alpha, cfg.steps,
                          random_start=cfg.random_start), None
    mode = {"msd_greedy": "greedy", "msd_random": "random", "fixed_mix": "fixed"}[cfg.method]
    output = msd_attack(model, x, y, mode, cfg.eps_inf, cfg.eps_l2,
                        cfg.alpha_inf, cfg.alpha_l2, cfg.steps,
                        random_start=cfg.random_start, collect_trace=trace)
    return output if trace else (output, None)


def _atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def _load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def run_training(cfg, loaders, checkpoint_root, result_root, device="cuda",
                 resume=True, stop_after_epoch=None):
    device = torch.device(device)
    run_dir = Path(checkpoint_root) / cfg.name
    result_dir = Path(result_root) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    config_file = result_dir / "config.json"
    config_dict = cfg.to_dict()
    config_dict["split_fingerprint"] = loaders["fingerprint"]
    if config_file.exists():
        old_config = json.loads(config_file.read_text(encoding="utf-8"))
        if old_config != config_dict:
            raise ValueError(f"Config differs from existing run {cfg.name}; use a new run name")
    else:
        config_file.write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
    set_seed(cfg.seed)
    model = Net().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr,
                                momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    if cfg.warmup_epochs > 0:
        if cfg.warmup_epochs >= cfg.epochs:
            raise ValueError("warmup_epochs must be smaller than epochs")
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.2, end_factor=1.0,
            total_iters=cfg.warmup_epochs,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs - cfg.warmup_epochs,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine],
            milestones=[cfg.warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs,
        )
    start_epoch, best_score, elapsed = 0, float("-inf"), 0.0
    history_path = result_dir / "history.jsonl"
    last_path = run_dir / "last.pth"
    best_path = run_dir / "best.pth"
    if resume and last_path.exists():
        state = _load_checkpoint(last_path)
        if state["config"] != config_dict:
            raise ValueError("Checkpoint configuration mismatch")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        start_epoch = state["epoch"]
        best_score = state["best_score"]
        elapsed = state["elapsed_seconds"]
        torch.set_rng_state(state["torch_rng"])
        np.random.set_state((state["numpy_rng"][0], np.asarray(state["numpy_rng"][1], dtype=np.uint32), *state["numpy_rng"][2:]))
        random.setstate(state["python_rng"])
        if torch.cuda.is_available() and "cuda_rng" in state:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resuming {cfg.name} from epoch {start_epoch}")
    if start_epoch >= cfg.epochs:
        print(f"{cfg.name} already completed {cfg.epochs} epochs")
        return {"name": cfg.name, "last": str(last_path), "best": str(best_path)}
    if stop_after_epoch is not None:
        if not 1 <= stop_after_epoch <= cfg.epochs:
            raise ValueError("stop_after_epoch must be within the training schedule")
        if start_epoch >= stop_after_epoch:
            print(f"{cfg.name} already reached epoch {start_epoch}")
            return {"name": cfg.name, "last": str(last_path), "best": str(best_path)}
    for epoch in range(start_epoch, cfg.epochs):
        if getattr(loaders["train"], "generator", None) is not None:
            loaders["train"].generator.manual_seed(cfg.seed + epoch)
        model.train()
        epoch_lr = optimizer.param_groups[0]["lr"]
        start = time.perf_counter()
        running_loss, correct, total, trace = 0.0, 0, 0, None
        for batch_id, (x, y) in enumerate(loaders["train"]):
            if cfg.max_batches is not None and batch_id >= cfg.max_batches:
                break
            x, y = x.to(device), y.to(device)
            x_adv, latest_trace = _attack(model, x, y, cfg, trace=(batch_id == 0 and cfg.method.startswith("msd") or batch_id == 0 and cfg.method == "fixed_mix"))
            if latest_trace is not None:
                trace = latest_trace
            model.train()
            optimizer.zero_grad(set_to_none=True)
            output = model(x_adv.detach())
            loss = F.cross_entropy(output, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.size(0)
            correct += (output.argmax(1) == y).sum().item()
            total += y.size(0)
        scheduler.step()
        epoch_seconds = time.perf_counter() - start
        elapsed += epoch_seconds
        row = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(total, 1),
            "train_attacked_accuracy": 100.0 * correct / max(total, 1),
            "train_n": total,
            "seconds": epoch_seconds,
            "elapsed_seconds": elapsed,
            "lr": epoch_lr,
            "lr_next": optimizer.param_groups[0]["lr"],
            "selection_diagnostic": trace,
        }
        if ((epoch + 1) % cfg.eval_every == 0 or (epoch + 1) == cfg.epochs):
            row["val_clean"] = evaluate_clean(model, loaders["probe"], device)
            row["val_pgd"] = evaluate_pgd(model, loaders["probe"], device,
                                          cfg.eps_inf, cfg.eps_l2,
                                          cfg.alpha_inf, cfg.alpha_l2,
                                          cfg.probe_steps, max_examples=loaders["probe_size"])
            score = row["val_clean"] if cfg.method == "natural" else row["val_pgd"]["score"]
            if score > best_score:
                best_score = score
                _atomic_save({"model_state": model.state_dict(), "epoch": epoch + 1,
                              "best_score": best_score, "config": config_dict}, best_path)
        row["best_score"] = best_score if best_score != float("-inf") else None
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        state = {
            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "epoch": epoch + 1,
            "best_score": best_score, "elapsed_seconds": elapsed, "config": config_dict,
            "torch_rng": torch.get_rng_state(), "numpy_rng": (np.random.get_state()[0], np.random.get_state()[1].tolist(), *np.random.get_state()[2:]),
            "python_rng": random.getstate(),
        }
        if torch.cuda.is_available():
            state["cuda_rng"] = torch.cuda.get_rng_state_all()
        _atomic_save(state, last_path)
        msg = f"[{cfg.name}] epoch {epoch+1}/{cfg.epochs} loss={row['train_loss']:.3f} train_acc={row['train_attacked_accuracy']:.1f}% {epoch_seconds:.1f}s"
        if "val_pgd" in row:
            msg += f" val_clean={row['val_clean']:.1f}% val_PGD_score={row['val_pgd']['score']:.1f}"
        print(msg, flush=True)
        if stop_after_epoch is not None and epoch + 1 >= stop_after_epoch:
            print(f"Paused {cfg.name} after epoch {epoch+1}; checkpoint saved")
            break
    return {"name": cfg.name, "last": str(last_path), "best": str(best_path)}


def load_trained_model(checkpoint_path, device="cpu"):
    model = Net().to(device)
    state = _load_checkpoint(checkpoint_path)
    model.load_state_dict(state["model_state"] if "model_state" in state else state)
    model.eval()
    return model


def export_for_platform(checkpoint_path, project_dir, verify=True):
    project_dir = Path(project_dir)
    model = load_trained_model(checkpoint_path, device="cpu")
    target = project_dir / Net.model_file
    model.save(str(target))
    if verify:
        restored = Net()
        restored.load_for_testing(project_dir=str(project_dir))
        model.eval()
        restored.eval()
        with torch.no_grad():
            sample = torch.rand(2, 3, 32, 32)
            if not torch.allclose(model(sample), restored(sample), atol=1e-6):
                raise AssertionError("Exported model predictions do not match the selected checkpoint")
    return target