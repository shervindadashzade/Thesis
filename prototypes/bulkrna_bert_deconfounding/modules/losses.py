import torch


def gaussian_kernel(x, y, sigma=0.1):
    x = x.unsqueeze(1)
    y = y.unsqueeze(0)

    distance = ((x - y) ** 2).mean(dim=-1)

    return torch.exp(-distance / (2 * sigma**2))


def mmd_loss(x, y, sigma=1.0):
    k_xx = gaussian_kernel(x, x, sigma)
    k_yy = gaussian_kernel(y, y, sigma)
    k_xy = gaussian_kernel(x, y, sigma)

    return k_xx.mean() + k_yy.mean() - 2 * k_xy.mean()
