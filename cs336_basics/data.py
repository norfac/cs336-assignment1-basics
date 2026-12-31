import torch
import numpy as np
import typing
import os

def data_loading(x, batch_size, context_length, device, rng=None):
    if rng is None:
        rng = np.random

    starts = rng.choice(
        len(x) - context_length,
        size=batch_size,
    )

    indices = starts[:, None] + np.arange(context_length + 1)

    batch = torch.as_tensor(
        x[indices],
        dtype=torch.long,
        device=device,
    )

    return batch[:, :-1], batch[:, 1:]


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out: str|os.PathLike | typing.BinaryIO | typing.IO[bytes]):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
    }
    torch.save(checkpoint, out)

def load_checkpoint(src: str|os.PathLike | typing.BinaryIO | typing.IO[bytes], model: torch.nn.Module, optimizer: torch.optim.Optimizer):
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    iteration = checkpoint["iteration"]

    return iteration