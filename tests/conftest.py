"""Dữ liệu giả tổng hợp nhỏ (giống cấu trúc WUSTL-IIoT) — không cần dataset thật."""
import numpy as np
import pandas as pd
import pytest


def make_iiot_like(n_per_class=(300, 60, 40), seed=0):
    rng = np.random.default_rng(seed)
    labels = ["normal", "DoS", "Reconn"]
    rows = []
    t0 = pd.Timestamp("2021-01-01 09:00:00")
    for k, (lab, n) in enumerate(zip(labels, n_per_class)):
        for i in range(n):
            rows.append(dict(
                StartTime=str(t0 + pd.Timedelta(seconds=int(rng.integers(0, 36000)))), LastTime="x",
                SrcAddr="10.0.0.%d" % rng.integers(1, 5), DstAddr="10.0.1.1", sIpId=1, dIpId=2, Target=int(k > 0),
                Proto=rng.choice(["tcp", "udp", "icmp"]), Sport=int(rng.integers(1000, 1010)), Dport=int(rng.choice([80, 502])),
                Mean=float(rng.normal(k, 0.5)), SrcBytes=float(rng.normal(100 * (k + 1), 20)),
                DstBytes=float(rng.normal(50, 10)), Dur=float(abs(rng.normal(k + 1, 0.3))), Traffic=lab))
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


@pytest.fixture(scope="session")
def raw_iiot_csv(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    p = d / "wustl_iiot_like.csv"
    make_iiot_like().to_csv(p, index=False)
    return str(p)
