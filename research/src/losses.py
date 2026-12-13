import torch
import torch.nn.functional as F


def ordinal_loss(logits, labels):
    probabilities = logits.float().softmax(dim=1)
    target_cdf = torch.arange(logits.shape[1], device=labels.device)[None, :] >= labels[:, None]
    return (probabilities.cumsum(dim=1) - target_cdf.float()).square().mean()


def objective(mode, logits, labels, teacher=None):
    ce = F.cross_entropy(logits.float(), labels, label_smoothing=.1 if mode == "teacher" else 0.)
    if mode in ("teacher", "ce"):
        return ce
    tau = 4.
    # Equation 3 orders the student first: KL(student || teacher).
    log_s = (logits.float() / tau).log_softmax(1)
    log_t = (teacher.detach().float() / tau).log_softmax(1)
    kd = tau ** 2 * (log_s.exp() * (log_s - log_t)).sum(1).mean()
    base = .4 * ce + .3 * kd
    if mode == "kd":
        return base
    if mode == "ordinal":
        return base + .3 * ordinal_loss(logits, labels)
    raise ValueError(mode)
