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


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out: str|os.PathLike | typing.BinaryIO | typing.IO[bytes], train_rng=None):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "iteration": iteration,
    }
    if train_rng is not None:
        checkpoint["train_rng_state"] = train_rng.bit_generator.state

    torch.save(checkpoint, out)

def load_checkpoint(src: str|os.PathLike | typing.BinaryIO | typing.IO[bytes], model: torch.nn.Module, optimizer: torch.optim.Optimizer, train_rng=None):
    checkpoint = torch.load(src)
    
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if train_rng is not None:
        if "train_rng_state" in checkpoint:
            train_rng.bit_generator.state = checkpoint["train_rng_state"]
        else:
            print("Warning: RNG state unavailable. Exact replay is not guaranteed.")

    return checkpoint["iteration"]