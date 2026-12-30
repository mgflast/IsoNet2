import torch


class Muon(torch.optim.Optimizer):
    """
    Muon optimizer (https://kellerjordan.github.io/posts/muon/) for the IsoNet2 networks.

    Convolution kernels are updated with the orthogonalized momentum of their gradient,
    where a kernel is treated as a matrix of (output channels, everything else).
    All other parameters (normalization layers, biases and the output layer) are updated
    with Adam at lr * adam_lr_factor. No weight decay.
    """

    def __init__(self, model, lr=5e-3, momentum=0.95, ns_steps=5, adam_lr_factor=0.05, betas=(0.9, 0.999), eps=1e-7):
        kernels, others = [], []
        for name, p in model.named_parameters():
            if p.ndim == 5 and not name.endswith("final.weight"):
                kernels.append(p)
            else:
                others.append(p)
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps, adam_lr_factor=adam_lr_factor, betas=betas, eps=eps)
        super().__init__([dict(params=kernels, use_muon=True), dict(params=others, use_muon=False)], defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            update = self._muon_update if group["use_muon"] else self._adam_update
            for p in group["params"]:
                if p.grad is not None:
                    update(p, p.grad.float(), self.state[p], group)
        return loss

    @staticmethod
    def _muon_update(p, grad, state, group):
        if not state:
            state["momentum_buffer"] = torch.zeros_like(p)
        buf = state["momentum_buffer"]
        buf.mul_(group["momentum"]).add_(grad)
        update = orthogonalize((grad + group["momentum"] * buf).flatten(1), group["ns_steps"])
        scale = max(1, update.shape[0] / update.shape[1]) ** 0.5
        p.add_(update.reshape(p.shape), alpha=-group["lr"] * scale)

    @staticmethod
    def _adam_update(p, grad, state, group):
        if not state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
        beta1, beta2 = group["betas"]
        state["step"] += 1
        state["exp_avg"].lerp_(grad, 1 - beta1)
        state["exp_avg_sq"].lerp_(grad * grad, 1 - beta2)
        avg = state["exp_avg"] / (1 - beta1 ** state["step"])
        avg_sq = state["exp_avg_sq"] / (1 - beta2 ** state["step"])
        p.addcdiv_(avg, avg_sq.sqrt() + group["eps"], value=-group["lr"] * group["adam_lr_factor"])


def orthogonalize(G, steps):
    """Newton-Schulz iteration: a matrix with the singular vectors of G and singular values close to 1."""
    transpose = G.shape[0] > G.shape[1]
    X = G.T if transpose else G
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = -4.7750 * A + 2.0315 * A @ A
        X = 3.4445 * X + B @ X
    return X.T if transpose else X
