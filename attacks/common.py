import torch
import torch.nn.functional as F


def project_linf(delta, x, eps):
    lower = (x - eps).clamp(0, 1)
    upper = (x + eps).clamp(0, 1)
    return (x + delta).maximum(lower).minimum(upper) - x


def project_l2(delta, x, eps):
    flat = delta.flatten(1)
    norm = flat.norm(p=2, dim=1).clamp_min(1e-12)
    scale = (eps / norm).clamp(max=1.0)
    delta = delta * scale.view(-1, 1, 1, 1)
    return (x + delta).clamp(0, 1) - x


def normalized_l2(gradient):
    denom = gradient.flatten(1).norm(p=2, dim=1).clamp_min(1e-12)
    return gradient / denom.view(-1, 1, 1, 1)


def random_delta(x, norm, eps):
    if norm == "linf":
        delta = torch.empty_like(x).uniform_(-eps, eps)
        return project_linf(delta, x, eps)
    if norm == "l2":
        direction = normalized_l2(torch.randn_like(x))
        radius = torch.rand(x.size(0), device=x.device).pow(1.0 / x[0].numel())
        return project_l2(direction * (eps * radius.view(-1, 1, 1, 1)), x, eps)
    raise ValueError(f"Unknown norm: {norm}")


def loss_per_example(model, x, y):
    return F.cross_entropy(model(x), y, reduction="none")


def union_feasible(delta, eps_inf, eps_l2, tolerance=1e-5):
    inf = delta.flatten(1).abs().max(dim=1).values <= eps_inf + tolerance
    l2 = delta.flatten(1).norm(p=2, dim=1) <= eps_l2 + tolerance
    return inf | l2


def attack_grad(model, x_adv, y):
    x_adv = x_adv.detach().requires_grad_(True)
    with torch.enable_grad():
        loss = F.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv, only_inputs=True)[0]
    return grad.detach()