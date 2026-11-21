import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from attacks.msd import msd_attack
from msd_eval import validate
from model import Net


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def make_scheduler(optimizer, epochs, warmup_epochs):
    if not (0 < warmup_epochs < epochs):
        raise ValueError("warmup_epochs must be between zero and epochs")
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.2, end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup_epochs,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


def train(config, train_loader, probe_loader, device, split_fingerprint):
    run_dir = Path(config["output_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "best.pth"
    last_path = run_dir / "last.pth"
    history_path = run_dir / "history.jsonl"
    settings_path = run_dir / "config.json"
    settings = dict(config)
    settings.pop("output_dir", None)
    settings["split_fingerprint"] = split_fingerprint

    if settings_path.exists():
        previous = json.loads(settings_path.read_text(encoding="utf8"))
        if previous != settings:
            raise ValueError("Existing run has different settings; use a new output directory")
    else:
        settings_path.write_text(json.dumps(settings, indent=2), encoding="utf8")

    set_seed(config["seed"])
    model = Net().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=config["lr"], momentum=config["momentum"],
        weight_decay=config["weight_decay"],
    )
    scheduler = make_scheduler(optimizer, config["epochs"], config["warmup_epochs"])
    first_epoch, best_score, best_epoch, stale = 0, float("-inf"), 0, 0

    if last_path.exists():
        state = load_checkpoint(last_path)
        if state["config"] != settings:
            raise ValueError("Saved checkpoint configuration mismatch")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        first_epoch = int(state["epoch"])
        best_score = float(state["best_score"])
        best_epoch = int(state["best_epoch"])
        stale = int(state["stale_checks"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print("RESUME epoch={}/{} best_epoch={} best_score={:.2f}".format(
            first_epoch, config["epochs"], best_epoch, best_score
        ), flush=True)

    if first_epoch >= config["epochs"]:
        print("TRAINING_COMPLETE epochs={}".format(first_epoch), flush=True)
        return

    for epoch in range(first_epoch, config["epochs"]):
        start_time = time.monotonic()
        model.train()
        lr = optimizer.param_groups[0]["lr"]
        if getattr(train_loader, "generator", None) is not None:
            train_loader.generator.manual_seed(config["seed"] + epoch)
        total_loss = correct = seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            x_adv = msd_attack(
                model, x, y,
                eps_inf=config["eps_inf"], eps_l2=config["eps_l2"],
                alpha_inf=config["alpha_inf"], alpha_l2=config["alpha_l2"],
                steps=config["attack_steps"], random_start=False,
            )
            model.train()
            optimizer.zero_grad(set_to_none=True)
            output = model(x_adv)
            loss = F.cross_entropy(output, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss at epoch {}".format(epoch + 1))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            correct += int(output.argmax(1).eq(y).sum().item())
            seen += len(y)
        scheduler.step()
        record = {
            "epoch": epoch + 1,
            "train_loss": total_loss / seen,
            "train_adv_accuracy": 100.0 * correct / seen,
            "lr": lr,
            "seconds": round(time.monotonic() - start_time, 2),
        }
        validation = ((epoch + 1) % config["eval_every"] == 0
                      or epoch + 1 == config["epochs"])
        improved = False
        if validation:
            metrics = validate(model, probe_loader, device,
                               steps=config["validation_steps"], seed=config["seed"])
            record["validation"] = metrics
            if metrics["score"] > best_score + config["min_delta"]:
                best_score = float(metrics["score"])
                best_epoch = epoch + 1
                stale = 0
                improved = True
            else:
                stale += 1
            record["best_score"] = best_score
        if improved:
            save_checkpoint(best_path, {
                "model_state": model.state_dict(),
                "epoch": best_epoch,
                "best_score": best_score,
                "config": settings,
            })
        payload = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch + 1,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "stale_checks": stale,
            "config": settings,
            "torch_rng": torch.get_rng_state(),
        }
        if device.type == "cuda":
            payload["cuda_rng"] = torch.cuda.get_rng_state_all()
        save_checkpoint(last_path, payload)
        with history_path.open("a", encoding="utf8") as f:
            f.write(json.dumps(record) + "\n")
        message = "epoch={}/{} lr={:.5f} loss={:.4f} adv_acc={:.2f}% time={:.1f}s".format(
            epoch + 1, config["epochs"], lr, record["train_loss"],
            record["train_adv_accuracy"], record["seconds"]
        )
        if validation:
            message += " val_clean={:.2f}% val_linf={:.2f}% val_l2={:.2f}% val_score={:.2f} best={} ({:.2f})".format(
                metrics["clean"], metrics["linf"], metrics["l2"], metrics["score"],
                best_epoch, best_score
            )
        print(message, flush=True)
        if (validation and config["patience"] > 0
                and stale >= config["patience"]):
            print("EARLY_STOP epoch={} best_epoch={} best_score={:.2f}".format(
                epoch + 1, best_epoch, best_score
            ), flush=True)
            break
    print("RUN_FINISHED best_epoch={} best_score={:.2f} run_dir={}".format(
        best_epoch, best_score, run_dir
    ), flush=True)