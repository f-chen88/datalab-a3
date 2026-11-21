import torch

from attacks.common import attack_grad, normalized_l2, project_l2, project_linf, random_delta


def pgd_attack(model, x, y, norm, eps, alpha, steps):
    delta = random_delta(x, norm, eps)
    for _ in range(steps):
        grad = attack_grad(model, x + delta, y)
        with torch.no_grad():
            if norm == "linf":
                delta = project_linf(delta + alpha * grad.sign(), x, eps)
            else:
                delta = project_l2(delta + alpha * normalized_l2(grad), x, eps)
    return (x + delta).detach()


def validate(model, loader, device, steps=10, seed=20261119):
    model.eval()
    correct_clean = correct_inf = correct_l2 = total = 0
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                clean = model(x).argmax(1).eq(y)
            inf_adv = pgd_attack(model, x, y, "linf", 0.03, 0.003, steps)
            l2_adv = pgd_attack(model, x, y, "l2", 0.5, 0.1, steps)
            with torch.no_grad():
                inf_correct = model(inf_adv).argmax(1).eq(y)
                l2_correct = model(l2_adv).argmax(1).eq(y)
            correct_clean += clean.sum().item()
            correct_inf += (clean & inf_correct).sum().item()
            correct_l2 += (clean & l2_correct).sum().item()
            total += len(y)
    return {
        "n": total,
        "clean": 100.0 * correct_clean / total,
        "linf": 100.0 * correct_inf / total,
        "l2": 100.0 * correct_l2 / total,
        "score": 100.0 * (correct_inf + correct_l2) / total,
        "attack": "PGD-{}".format(steps),
    }