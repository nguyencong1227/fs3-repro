"""Kiến trúc baseline.

FNN       : 50-30-20 ReLU (Dina et al., IEEE Access 2022, mục 3.4)
CNN       : Conv1D(32,k=3)-MaxPool(2)-Dense(100)-Dense(C)
CNNBiLSTM : Sinha & Manollas 2020 (repo razor08, notebook UNSW)
PBDID     : Zeeshan et al. 2021 (repo nuttysunday): Embedding(16,6)-LSTM(20)-LSTM(20)-Dense
DBN       : Belarbi et al. 2022 (repo othmbela): 5 RBM d-128-256-128-128-64, CD-1
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FNN(nn.Module):
    def __init__(s, d, C):
        super().__init__()
        s.n = nn.Sequential(nn.Linear(d, 50), nn.ReLU(), nn.Linear(50, 30), nn.ReLU(), nn.Linear(30, 20), nn.ReLU(), nn.Linear(20, C))

    def forward(s, x):
        return s.n(x)


class CNN(nn.Module):
    def __init__(s, d, C):
        super().__init__()
        s.c = nn.Conv1d(1, 32, 3)
        s.p = nn.MaxPool1d(2)
        s.f = nn.Sequential(nn.Flatten(), nn.Linear(32 * ((d - 2) // 2), 100), nn.ReLU(), nn.Linear(100, C))

    def forward(s, x):
        return s.f(s.p(F.relu(s.c(x.unsqueeze(1)))))


class CNNBiLSTM(nn.Module):
    def __init__(s, d, C):
        super().__init__()
        s.c = nn.Conv1d(1, 64, 64, padding="same")
        s.p1 = nn.MaxPool1d(10, ceil_mode=True)
        s.b1 = nn.BatchNorm1d(64)
        s.l1 = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        s.p2 = nn.MaxPool1d(5)
        s.b2 = nn.BatchNorm1d(1)
        s.l2 = nn.LSTM(1, 128, batch_first=True, bidirectional=True)
        s.dr = nn.Dropout(0.6)
        s.o = nn.Linear(256, C)

    def forward(s, x):
        h = s.b1(s.p1(F.relu(s.c(x.unsqueeze(1)))))                 # (B,64,L/10)
        _, (hn, _) = s.l1(h.transpose(1, 2))
        h = torch.cat([hn[0], hn[1]], 1)                            # (B,128)
        h = s.b2(s.p2(h.unsqueeze(1)))                              # (B,1,25)
        _, (hn, _) = s.l2(h.transpose(1, 2))
        h = torch.cat([hn[0], hn[1]], 1)                            # (B,256)
        return s.o(s.dr(h))


class PBDID(nn.Module):
    def __init__(s, d, C):
        super().__init__()
        s.e = nn.Embedding(16, 6)
        s.d1 = nn.Dropout(0.1)
        s.l1 = nn.LSTM(6, 20, batch_first=True)
        s.d2 = nn.Dropout(0.1)
        s.l2 = nn.LSTM(20, 20, batch_first=True)
        s.o = nn.Linear(20, C)

    def forward(s, x):
        h, _ = s.l1(s.d1(s.e(x.long().clamp(0, 15))))
        _, (hn, _) = s.l2(s.d2(h))
        return s.o(hn[0])


class RBM(nn.Module):
    def __init__(s, nv, nh):
        super().__init__()
        s.W = nn.Parameter(torch.randn(nv, nh) * 0.01)
        s.vb = nn.Parameter(torch.zeros(nv))
        s.hb = nn.Parameter(torch.zeros(nh))

    def ph(s, v):
        return torch.sigmoid(F.linear(v, s.W.t(), s.hb))

    def pv(s, h):
        return torch.sigmoid(F.linear(h, s.W, s.vb))

    def energy(s, v):
        return -torch.mv(v, s.vb) - F.softplus(F.linear(v, s.W.t(), s.hb)).sum(1)

    def forward(s, x):
        return s.ph(x)

    def fit(s, X, epochs=10, bs=64, lr=0.1, mom=0.9, g=None):
        opt = torch.optim.SGD(s.parameters(), lr=lr, momentum=mom)
        for ep in range(epochs):
            for idx in torch.randperm(len(X), generator=g).split(bs):
                v = X[idx]
                h = torch.bernoulli(s.ph(v))
                vs = torch.bernoulli(s.pv(h)).detach()
                cost = s.energy(v).mean() - s.energy(vs).mean()
                opt.zero_grad()
                cost.backward()
                opt.step()


class DBN(nn.Module):
    def __init__(s, d, C, hid=(128, 256, 128, 128, 64)):
        super().__init__()
        dims = [d] + list(hid)
        s.rbms = nn.ModuleList([RBM(dims[i], dims[i + 1]) for i in range(len(hid))])
        s.fc = nn.Linear(hid[-1], C)

    def forward(s, x):
        for r in s.rbms:
            x = r(x)
        return s.fc(x)
