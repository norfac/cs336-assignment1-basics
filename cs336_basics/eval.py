import torch
from cs336_basics.training import cross_entropy
from cs336_basics.data import data_loading
import numpy as np

@torch.no_grad()
def evaluate(model, val_data, batch_size,
             context_length, device, num_batches=20, rng=None):

    model.eval()
    losses = []

    if rng is None:
        val_rng = np.random.default_rng(43)
    else:
        val_rng = rng
        
    for _ in range(num_batches):
        x, y = data_loading(
            val_data, batch_size, context_length, device, rng=val_rng
        )

        logits = model(x)

        loss = cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        ).mean()

        losses.append(loss.item())

    model.train()
    return np.mean(losses)