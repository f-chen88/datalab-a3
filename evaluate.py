import json
from pathlib import Path

import torch

from attacks.pgd import pgd_attack


def evaluate_clean(model, loader, device, max_examples=None):
    model.eval()
    correct, total = 0, 0
    with torch.inference_mode():
        for x, y in loader:
            if max_examples is not None and total >= max_examples:
                break
            n = min(len(y), max_examples - total) if max_examples is not None else len(y)
            x, y = x[:n].to(device), y[:n].to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += n
    if total == 0:
        raise ValueError("Evaluation data is empty")
    return 100.0 * correct / total


def _gather(loader, device, max_examples=None):
    images, labels, count = [], [], 0
    for x, y in loader:
        if max_examples is not None and count >= max_examples:
            break
        n = min(len(y), max_examples - count) if max_examples is not None else len(y)
        images.append(x[:n].to(device))
        labels.append(y[:n].to(device))
        count += n
    if not images:
        raise ValueError("Evaluation data is empty")
    return torch.cat(images), torch.cat(labels)


def _metrics(clean_correct, inf_correct, l2_correct, prefix=""):
    both = clean_correct & inf_correct & l2_correct
    a_clean = clean_correct.float().mean().item() * 100
    a_inf = (clean_correct & inf_correct).float().mean().item() * 100
    a_l2 = (clean_correct & l2_correct).float().mean().item() * 100
    return {
        "clean": a_clean, "linf": a_inf, "l2": a_l2,
        "score": a_inf + a_l2,
        "both": both.float().mean().item() * 100,
        "n": int(len(clean_correct)),
        "clean_correct_n": int(clean_correct.sum().item()),
        "linf_correct_n": int((clean_correct & inf_correct).sum().item()),
        "l2_correct_n": int((clean_correct & l2_correct).sum().item()),
        "both_correct_n": int(both.sum().item()),
        "attack": prefix,
    }


def evaluate_pgd(model, loader, device, eps_inf=0.03, eps_l2=0.5,
                 alpha_inf=0.003, alpha_l2=0.02, steps=10, max_examples=256,
                 seed=20261119):
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        return _evaluate_pgd_impl(model, loader, device, eps_inf, eps_l2,
                                  alpha_inf, alpha_l2, steps, max_examples)


def _evaluate_pgd_impl(model, loader, device, eps_inf, eps_l2,
                       alpha_inf, alpha_l2, steps, max_examples):
    model.eval()
    clean_flags, inf_flags, l2_flags = [], [], []
    evaluated = 0
    for x, y in loader:
        if max_examples is not None and evaluated >= max_examples:
            break
        n = min(len(y), max_examples - evaluated) if max_examples is not None else len(y)
        x, y = x[:n].to(device), y[:n].to(device)
        with torch.no_grad():
            clean = (model(x).argmax(1) == y)
        inf_adv = pgd_attack(model, x, y, "linf", eps_inf, alpha_inf, steps)
        l2_adv = pgd_attack(model, x, y, "l2", eps_l2, alpha_l2, steps)
        with torch.no_grad():
            inf = model(inf_adv).argmax(1) == y
            l2 = model(l2_adv).argmax(1) == y
        clean_flags.append(clean.cpu())
        inf_flags.append(inf.cpu())
        l2_flags.append(l2.cpu())
        evaluated += n
    return _metrics(torch.cat(clean_flags), torch.cat(inf_flags),
                    torch.cat(l2_flags), prefix=f"PGD-{steps}")


def evaluate_apgd(model, loader, device, max_examples=256, batch_size=64,
                  eps_inf=0.03, eps_l2=0.5, steps=100, restarts=1,
                  eot=5, seed=20261119):
    try:
        from autoattack import AutoAttack
    except ImportError as exc:
        raise ImportError("Install AutoAttack with: pip install git+https://github.com/fra31/auto-attack.git") from exc
    model.eval()
    x, y = _gather(loader, device, max_examples)
    with torch.no_grad():
        clean = (model(x).argmax(1) == y)
    flags = {}
    for norm, epsilon in (("Linf", eps_inf), ("L2", eps_l2)):
        adversary = AutoAttack(model, norm=norm, eps=epsilon,
                               version="custom", attacks_to_run=["apgd-ce"],
                               seed=seed, device=device, verbose=False)
        adversary.apgd.n_iter = steps
        adversary.apgd.n_restarts = restarts
        adversary.apgd.eot_iter = eot
        adversary.apgd.loss = "ce"
        x_adv = adversary.run_standard_evaluation(x, y, bs=batch_size)
        with torch.no_grad():
            flags[norm] = (model(x_adv).argmax(1) == y).cpu()
        del adversary, x_adv
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = _metrics(clean.cpu(), flags["Linf"], flags["L2"], prefix="APGD-CE")
    result.update({"iterations": steps, "restarts": restarts, "eot": eot, "seed": seed})
    return result


def save_metrics(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")