import torch

from .common import (
    attack_grad, loss_per_example, normalized_l2, project_l2,
    project_linf, random_delta,
)


def msd_attack(model, x, y, eps_inf=0.03, eps_l2=0.5,
               alpha_inf=0.003, alpha_l2=0.1, steps=10,
               random_start=False):
    x = x.detach()
    was_training = model.training
    model.eval()
    try:
        if random_start:
            chosen = torch.rand(x.size(0), device=x.device) < 0.5
            delta_inf = random_delta(x, "linf", eps_inf)
            delta_l2 = random_delta(x, "l2", eps_l2)
            delta = torch.where(chosen[:, None, None, None], delta_inf, delta_l2)
        else:
            delta = torch.zeros_like(x)
        for _ in range(steps):
            grad = attack_grad(model, x + delta, y)
            with torch.no_grad():
                inf_candidate = project_linf(
                    delta + alpha_inf * grad.sign(), x, eps_inf
                )
                l2_candidate = project_l2(
                    delta + alpha_l2 * normalized_l2(grad), x, eps_l2
                )
                loss_inf = loss_per_example(model, x + inf_candidate, y)
                loss_l2 = loss_per_example(model, x + l2_candidate, y)
                choose_inf = loss_inf >= loss_l2
                delta = torch.where(choose_inf[:, None, None, None],
                                    inf_candidate, l2_candidate)
        return (x + delta).detach()
    finally:
        model.train(was_training)