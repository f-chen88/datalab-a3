import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch


def history_frame(result_root, run_name):
    path = Path(result_root) / run_name / "history.jsonl"
    if not path.exists():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in path.read_text().splitlines() if line])


def plot_history(result_root, run_names):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    any_data = False
    for name in run_names:
        df = history_frame(result_root, name)
        if df.empty:
            continue
        any_data = True
        axs[0].plot(df["epoch"], df["train_loss"], label=name)
        valid = df.dropna(subset=["val_clean"]) if "val_clean" in df else pd.DataFrame()
        if not valid.empty:
            axs[1].plot(valid["epoch"], valid["val_clean"], label=name)
    axs[0].set(title="Training loss", xlabel="Epoch", ylabel="Cross-entropy")
    axs[1].set(title="Validation clean accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
    if any_data:
        for ax in axs:
            ax.legend()
    plt.tight_layout()
    plt.show()


def show_attacks(x, adversarial_images, y, predictions=None):
    ncols = 1 + len(adversarial_images)
    fig, axes = plt.subplots(2, ncols, figsize=(3.3 * ncols, 6))
    entries = [("Clean", x)] + list(adversarial_images.items())
    for col, (label, image) in enumerate(entries):
        clean = x[0].detach().cpu()
        current = image[0].detach().cpu()
        axes[0, col].imshow(current.permute(1, 2, 0).clamp(0, 1))
        axes[0, col].set_title(label)
        difference = current - clean
        scale = max(difference.abs().max().item(), 1e-6)
        axes[1, col].imshow(((difference / scale) * 0.5 + 0.5).permute(1, 2, 0).clamp(0, 1))
        axes[1, col].set_title(f"Scaled perturbation (max={scale:.4f})")
        for row in (0, 1):
            axes[row, col].axis("off")
    plt.suptitle(f"True label: {int(y[0])}" + (f" | predictions: {predictions}" if predictions else ""))
    plt.tight_layout()
    plt.show()


def comparison_frame(metric_root, run_names):
    rows = []
    for name in run_names:
        file = Path(metric_root) / f"{name}.json"
        if not file.exists():
            rows.append({"Method": name, "Status": "Not evaluated"})
            continue
        obj = json.loads(file.read_text(encoding="utf-8"))
        pgd = obj.get("pgd", {})
        apgd = obj.get("apgd", {})
        rows.append({
            "Method": name,
            "Status": "APGD complete" if apgd else ("PGD only" if pgd else "Not evaluated"),
            "Clean %": round(apgd.get("clean", pgd.get("clean", float("nan"))), 2),
            "PGD L∞ %": round(pgd.get("linf", float("nan")), 2),
            "PGD L2 %": round(pgd.get("l2", float("nan")), 2),
            "PGD score": round(pgd.get("score", float("nan")), 2),
            "APGD L∞ %": round(apgd.get("linf", float("nan")), 2),
            "APGD L2 %": round(apgd.get("l2", float("nan")), 2),
            "APGD score": round(apgd.get("score", float("nan")), 2),
            "APGD both %": round(apgd.get("both", float("nan")), 2),
            "APGD n": apgd.get("n"),
            "PGD both %": round(pgd.get("both", float("nan")), 2),
            "PGD n": pgd.get("n"),
        })
    return pd.DataFrame(rows)