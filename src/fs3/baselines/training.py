"""Vòng huấn luyện chung cho baseline (Adam, early stopping theo loss valtest, khôi phục trạng thái tốt nhất)."""
import copy

import numpy as np
import torch


def predict(model, X, bs=65536):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs])).argmax(1).numpy())
    return np.concatenate(out)


def val_loss(model, X, y, loss, bs=65536):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            tot += loss(model(torch.from_numpy(X[i:i + bs])), torch.from_numpy(y[i:i + bs]).long()).item() * len(X[i:i + bs])
    return tot / len(X)


def fit(model, X, y, Xv, yv, loss, bs, epochs, patience, seed, params=None, lr=1e-3, early=True):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y).long()
    best, state, wait, ep_run = np.inf, copy.deepcopy(model.state_dict()), 0, 0
    for ep in range(epochs):
        model.train()
        ep_run += 1
        for idx in torch.randperm(len(yt), generator=g).split(bs):
            l = loss(model(Xt[idx]), yt[idx])
            opt.zero_grad()
            l.backward()
            opt.step()
        if not early:
            continue
        v = val_loss(model, Xv, yv, loss)
        if v < best - 1e-6:
            best, state, wait = v, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    if early:
        model.load_state_dict(state)
    return ep_run


def ros(X, y, n_classes, seed, mode="all"):
    """Random oversampling: 'all' = mọi lớp lên bằng lớp lớn nhất; 'minority' = chỉ lớp nhỏ nhất."""
    rng = np.random.default_rng(seed)
    cnt = np.bincount(y, minlength=n_classes)
    mx = cnt.max()
    idx = [np.arange(len(y))]
    targets = [k for k in range(n_classes) if cnt[k] > 0] if mode == "all" else [int(np.argmin(np.where(cnt > 0, cnt, np.inf)))]
    for k in targets:
        if cnt[k] < mx:
            idx.append(rng.choice(np.where(y == k)[0], mx - cnt[k], replace=True))
    idx = np.concatenate(idx)
    return X[idx], y[idx]
