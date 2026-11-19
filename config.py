from dataclasses import asdict, dataclass
from typing import Optional


@dataclass
class TrainConfig:
    name: str
    method: str
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 0.0005
    steps: int = 10
    eps_inf: float = 0.03
    eps_l2: float = 0.5
    alpha_inf: float = 0.003
    alpha_l2: float = 0.02
    seed: int = 20261119
    eval_every: int = 5
    probe_steps: int = 5
    train_limit: Optional[int] = None
    max_batches: Optional[int] = None
    warmup_epochs: int = 0
    random_start: bool = True

    def to_dict(self):
        result = asdict(self)
        if self.warmup_epochs == 0:
            result.pop("warmup_epochs")
        if self.random_start:
            result.pop("random_start")
        return result


def make_config(method, mode="smoke", seed=20261119):
    methods = {
        "natural": "natural",
        "pgd_linf": "pgd_linf",
        "pgd_l2": "pgd_l2",
        "msd_greedy": "msd_greedy",
        "msd_random": "msd_random",
        "fixed_mix": "fixed_mix",
    }
    if method not in methods:
        raise ValueError(f"Unknown method: {method}")
    config = TrainConfig(name=method, method=methods[method], seed=seed)
    if mode == "smoke":
        config.epochs = 1
        config.steps = 2
        config.probe_steps = 2
        config.train_limit = 64
        config.max_batches = 2
        config.batch_size = 16
        config.eval_every = 1
        config.lr = 0.01
    elif mode == "pilot":
        config.epochs = 10
        config.lr = 0.01
        config.steps = 3
        config.probe_steps = 3
        config.train_limit = 2048
        config.batch_size = 64
        config.eval_every = 1
    elif mode == "full":
        config.epochs = 30
        config.lr = 0.05
        config.warmup_epochs = 3
        config.steps = 10
        config.probe_steps = 10
        config.alpha_l2 = 0.1
        config.random_start = False
    else:
        raise ValueError("mode must be smoke, pilot, or full")
    return config