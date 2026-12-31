import torch


def mse_loss(predictions, targets):
    return ((predictions - targets) ** 2).mean()


def mae_loss(predictions, targets):
    return (predictions - targets).abs().mean()


def cross_entropy_loss(logits, targets):
    shifted = logits - logits.amax(dim=-1, keepdim=True)

    log_probs = shifted - torch.log(
        torch.exp(shifted).sum(dim=-1, keepdim=True)
    )

    return -log_probs[
        torch.arange(logits.shape[0], device=logits.device),
        targets
    ].mean()