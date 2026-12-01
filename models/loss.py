import torch


def gradient1_loss(volume_gt, volume_predict, loss_func):
    gdx_real = volume_gt[1:, :, :] - volume_gt[:-1, :, :]
    gdy_real = volume_gt[:, 1:, :] - volume_gt[:, :-1, :]
    gdz_real = volume_gt[:, :, 1:] - volume_gt[:, :, :-1]
    gdx_fake = volume_predict[1:, :, :] - volume_predict[:-1, :, :]
    gdy_fake = volume_predict[:, 1:, :] - volume_predict[:, :-1, :]
    gdz_fake = volume_predict[:, :, 1:] - volume_predict[:, :, :-1]
    gd_loss = loss_func(gdx_real, gdx_fake) + loss_func(gdy_real, gdy_fake) + loss_func(gdz_real, gdz_fake)
    return gd_loss


def l2_regularization(model, include_1d=False, device=None):
    """显式 L2 正则项：0.5 * sum(w^2)。

    与 Adam 的 ``weight_decay`` 是两套机制：后者是解耦的梯度衰减，这里返回的是
    可以直接加到 ``G_loss`` 上的独立损失项。两者同时开启会叠加。

    Args:
        model: 任意 ``nn.Module``，对其全部可训练参数求和。
        include_1d: 是否也惩罚一维参数（偏置、归一化层的 weight/scale）。
            默认 ``False``，即只惩罚二维及以上的权重，这是常见做法。
        device: 模型没有任何可训练参数时返回零标量所使用的设备。

    Returns:
        0 维张量，可直接与其它损失相加。
    """
    total = None
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if not include_1d and param.ndim <= 1:
            continue
        term = param.pow(2).sum()
        total = term if total is None else total + term

    if total is None:  # 理论上不会发生：模型总有可训练参数
        return torch.zeros((), device=device)
    return 0.5 * total
