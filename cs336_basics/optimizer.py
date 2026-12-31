import torch
import math
import numpy as np

from collections.abc import Iterable, Callable
from typing import Optional


class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        
        defaults = dict(lr=lr)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        # during the training loop, this will be called afrer backward pass
        # so we have access to the gradients on the last batch

        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p] # get state associated with p
                t = state.get("t", 0) # get iteration number from the state or 0
                grad = p.grad.data # get the gradient of loss with respect to p

                p.data -= lr / math.sqrt(t + 1) * grad # update the parameter p in-place 
                state["t"] = t + 1 # increment the iteration number in the state

        return loss


# AdamW is stateful 
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
            
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            eps = group["eps"]
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            betas = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p] # get state associated with p

                if "m" not in state:
                    state["m"] = torch.zeros_like(p)
                if "v" not in state:
                    state["v"] = torch.zeros_like(p)
                m = state["m"]
                v = state["v"]
                t = state.get("t", 1) # get iteration number from the state or 1

                grad = p.grad.data # compute the gradient of loss with respect to p
                lr_t = lr * np.sqrt(1 - betas[1] ** t) / (1 - betas[0] ** t) # compute the adjusted lr for iteration t, no need to be persistent

                p.data -= lr * weight_decay * p.data # apply weight decay to the parameter p in-place

                m = betas[0] * m + (1 - betas[0]) * grad # update the first moment estimate
                v = betas[1] * v + (1 - betas[1]) * grad**2  # update the second momoent estimate
                p.data -= lr_t * m / (torch.sqrt(v) + eps) # apply moment-adjusred weight updates

                state["t"] = t + 1 # increment the iteration number in the state
                state["m"] = m
                state["v"] = v

        return loss




def learning_rate_schedule(t, lr_max, lr_min, T_w, T_c):
    lr = None
    if t < T_w:
        lr = t / T_w * lr_max
    elif T_w <= t <= T_c:
        lr = lr_min + 0.5 * (1. + np.cos((t - T_w)/(T_c - T_w) * np.pi)) * (lr_max - lr_min)
    elif t > T_c:
        lr = lr_min
    return float(lr)

def gradient_clipping(parameters, max_l2_norm, eps=1e-6):
    # The required norm is across all parameter gradients together, treated as one concatenated vector
    params_with_grad = [p for p in parameters if p.grad is not None]
    if len(params_with_grad) == 0:
        return
    
    gnorm = torch.zeros((), device=params_with_grad[0].device, dtype=params_with_grad[0].dtype)
    for p in params_with_grad:
        with torch.no_grad():
            gnorm += torch.sum(p.grad ** 2)

    gnorm = torch.sqrt(gnorm)
    scale = min(1., max_l2_norm / (gnorm + eps))
    for p in params_with_grad:
        with torch.no_grad():
            p.grad *= scale