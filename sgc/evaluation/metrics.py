import torch


def mse(y_pred, y_true):
    return ((y_pred - y_true) ** 2).mean()


def rmse(y_pred, y_true):
    return torch.sqrt(mse(y_pred, y_true))


def mae(y_pred, y_true):
    return (y_pred - y_true).abs().mean()


def r2(y_pred, y_true):
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()

    return 1 - ss_res / ss_tot