import torch

from .common import (
    attack_grad, loss_per_example, normalized_l2, project_l2,
    project_linf, random_delta,
)


def msd_attack(model, x, y, mode="greedy", eps_inf=0.03, eps_l2=0.5,
               alpha_inf=0.003, alpha_l2=0.02, steps=10,
               random_start=True, collect_trace=False):
    if mode not in ("greedy", "random", "fixed"):
        raise ValueError("mode must be greedy, random, or fixed")
    x = x.detach()
    n = x.shape[0]
    device = x.device
    was_training = model.training
    model.eval()
    selections = []
    gap_sum = torch.zeros(steps, dtype=torch.float64)
    try:
        with torch.no_grad():
            selected_inf = torch.rand(n, device=device) < 0.5
            if random_start:
                inf_delta = random_delta(x, "linf", eps_inf)
                l2_delta = random_delta(x, "l2", eps_l2)
                delta = torch.where(selected_inf[:, None, None, None], inf_delta, l2_delta)
            else:
                delta = torch.zeros_like(x)
        for t in range(steps):
            grad = attack_grad(model, x + delta, y)
            with torch.no_grad():
                inf_candidate = project_linf(delta + alpha_inf * grad.sign(), x, eps_inf)
                l2_candidate = project_l2(delta + alpha_l2 * normalized_l2(grad), x, eps_l2)
                if mode == "fixed":
                    choose_inf = selected_inf
                else:
                    loss_inf = loss_per_example(model, x + inf_candidate, y)
                    loss_l2 = loss_per_example(model, x + l2_candidate, y)
                    if collect_trace:
                        gap_sum[t] = (loss_inf - loss_l2).mean().double().cpu()
                    choose_inf = loss_inf >= loss_l2 if mode == "greedy" else (torch.rand(n, device=device) < 0.5)
                delta = torch.where(choose_inf[:, None, None, None], inf_candidate, l2_candidate)
                if collect_trace:
                    selections.append(choose_inf.detach().cpu())
        output = (x + delta).detach()
        if not collect_trace:
            return output
        selected = torch.stack(selections, dim=0)
        switch_rate = (selected[1:] != selected[:-1]).float().mean().item() if steps > 1 else 0.0
        trace = {
            "selection_linf_by_step": selected.float().mean(dim=1).tolist(),
            "switch_rate": switch_rate,
            "switch_count_per_image": (selected[1:] != selected[:-1]).sum(dim=0).float().mean().item() if steps > 1 else 0.0,
            "candidate_loss_gap_by_step": gap_sum.tolist() if mode != "fixed" else [],
            "mode": mode,
            "steps": steps,
            "n": n,
        }
        return output, trace
    finally:
        model.train(was_training)