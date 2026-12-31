import torch
import numpy as np
import typing
import os

def data_loading(x, batch_size, context_length, device):
    sampled_index = np.random.choice(len(x) - context_length, size=batch_size)
    sampled_seqs = torch.zeros((batch_size, context_length), dtype=torch.long, device=device)
    next_token_targets = torch.zeros((batch_size, context_length), dtype=torch.long, device=device)

    for i in range(batch_size):
        sampled_seqs[i] = torch.as_tensor(
            x[sampled_index[i] : sampled_index[i]+context_length].copy(),
            dtype=torch.long, 
            device=device
            )
        next_token_targets[i] = torch.as_tensor(
            x[sampled_index[i] + 1 : sampled_index[i]+ 1 + context_length].copy(), 
            dtype=torch.long, 
            device=device
            ) 

    return sampled_seqs, next_token_targets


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