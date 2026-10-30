"""Hàm mất mát: focal (alpha, gamma theo mục 4.3.1 của bài) và soft-Dice làm phẳng."""
import torch.nn.functional as F

# (alpha, gamma) theo FS3 mục 4.3.1
FOCAL = {"bot": {"FNN": (2.0, 1.0), "CNN": (5.0, 5.0)}, "iiot": {"FNN": (0.15, 2.5), "CNN": (0.3, 2.0)},
         "ehms": {"FNN": (2.0, 2.0), "CNN": (0.2, 2.0)}}


def focal(alpha, gamma):
    def f(logits, y):
        logp = F.log_softmax(logits, 1).gather(1, y[:, None]).squeeze(1)
        pt = logp.exp()
        return (-alpha * (1 - pt) ** gamma * logp).mean()
    return f


def dice(logits, y, smooth=1e-7):
    P = F.softmax(logits, 1)
    Y = F.one_hot(y, P.shape[1]).float()
    return 1 - (2 * (P * Y).sum() + smooth) / (P.sum() + Y.sum() + smooth)
