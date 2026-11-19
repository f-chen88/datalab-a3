import torch
from .common import attack_grad, normalized_l2, project_l2, project_linf, random_delta


def pgd_attack(model, x, y, norm="linf", eps=0.03, alpha=0.003,
               steps=10, random_start=True):
    if norm not in ("linf", "l2"):
        raise ValueError("norm must be 'linf' or 'l2'")
    x = x.detach()
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            delta = random_delta(x, norm, eps) if random_start else torch.zeros_like(x)
        for _ in range(steps):
            grad = attack_grad(model, x + delta, y)
            with torch.no_grad():
                if norm == "linf":
                    delta = project_linf(delta + alpha * grad.sign(), x, eps)
                else:
                    delta = project_l2(delta + alpha * normalized_l2(grad), x, eps)
        return (x + delta).detach()
    finally:
        model.train(was_training)