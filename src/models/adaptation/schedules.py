"""Learning-rate and gradient-reversal schedules shared by UDA methods."""
import numpy as np
import torch

def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine learning rate decay down to 5% initial lr with linear warmup."""
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine_decay = 0.5 * (1.0 + np.cos(np.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)



def compute_grl_alpha(current_step: int, total_steps: int) -> float:
    """Computes Ganin GRL adaptation schedule: alpha(p) = 2 / (1 + exp(-10*p)) - 1."""
    if total_steps <= 0:
        return 1.0
    p = float(current_step) / float(total_steps)
    p = min(max(p, 0.0), 1.0)
    alpha = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0
    return float(alpha)

