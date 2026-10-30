"""Pha 2: tinh chỉnh encoder bằng contrastive learning trên S mẫu mỗi lớp.

TripletMarginLoss(margin=0.1) + MultiSimilarityMiner(epsilon=0.1); batch 5; Adam lr=1e-3, wd=1e-6;
tối đa `epochs` epoch; early stopping (delta=0, patience) theo loss trên valtest; nạp lại trạng thái tốt nhất.
"""
import copy

import numpy as np
import torch


def triplet_loss(out, y):
    from pytorch_metric_learning import losses, miners
    loss_func = losses.TripletMarginLoss(margin=0.1)
    miner = miners.MultiSimilarityMiner(epsilon=0.1)
    return loss_func(out, y, miner(out, y))


def finetune(enc, Xs, ys, Xv, yv, seed, epochs=100, patience=30, batch_size=5):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam([q for q in enc.parameters() if q.requires_grad], lr=1e-3, weight_decay=1e-6)
    Xs_t, ys_t = torch.from_numpy(Xs), torch.from_numpy(ys).long()
    Xv_t, yv_t = torch.from_numpy(Xv), torch.from_numpy(yv).long()
    best, best_state, wait, hist = np.inf, copy.deepcopy(enc.state_dict()), 0, []
    for ep in range(epochs):
        enc.train()
        tot = sl = 0
        for idx in torch.randperm(len(ys_t), generator=g).split(batch_size):
            o = enc(Xs_t[idx])
            loss = triplet_loss(o, ys_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += len(idx)
            sl += len(idx) * loss.item()
        enc.eval()
        vt = vs = 0
        with torch.no_grad():
            for idx in torch.randperm(len(yv_t), generator=g).split(batch_size):
                vl = triplet_loss(enc(Xv_t[idx]), yv_t[idx]).item()
                vt += len(idx)
                vs += len(idx) * vl
        v = vs / vt
        hist.append((ep, sl / tot, v))
        if v < best:  # lưu khi cải thiện chặt
            best, best_state, wait = v, copy.deepcopy(enc.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    enc.load_state_dict(best_state)
    enc.eval()
    return enc, hist, best
