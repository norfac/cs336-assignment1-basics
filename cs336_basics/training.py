import torch
from einops import rearrange, einsum

def cross_entropy(logits, targets):
    """
    Computes the cross-entropy loss between logits and targets.

    Args:
        logits (torch.Tensor): The predicted logits of shape (N, C), where N is the number of samples and C is the number of classes.
        targets (torch.Tensor): The ground truth labels of shape (N,) containing class indices.


    """
    arr = logits - torch.max(logits, dim=-1, keepdim=True).values

    loss = - arr[torch.arange(logits.size(0)), targets] + torch.log(torch.sum(torch.exp(arr), dim=-1)) 

    return loss


def perplexity(logits, targets):
    """
    perplexity = exp( 1/N * sum_i^N cross_entropy(logits[i], targets[i]) )

    """

    return torch.exp(torch.mean(cross_entropy(logits, targets)))