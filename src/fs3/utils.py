"""Tiện ích chung: luồng CPU, ghi JSONL, mở rộng biến môi trường trong đường dẫn."""
import json
import os
import re

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

# Giá trị mặc định cho các biến môi trường dùng trong configs/*.yaml
DEFAULT_ENV = {
    "DATA_DIR": "./data",      # thư mục chứa các split đã chuẩn bị (data_iiot, data_bot, ...)
    "RAW_DIR": "./data/raw",   # thư mục chứa CSV gốc của các bộ dữ liệu
    "OUT_DIR": "./runs",       # thư mục ghi kết quả JSONL
    "THREADS": "6",            # số luồng CPU (máy dùng chung: <= 6)
}


def expand(value):
    """Thay ${VAR} hoặc ${VAR:-mặc_định} bằng biến môi trường; rồi mở rộng ~."""
    if not isinstance(value, str):
        return value

    def rep(m):
        name, default = m.group(1), m.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        return DEFAULT_ENV.get(name, m.group(0))

    return os.path.expanduser(_VAR.sub(rep, value))


def set_threads(n):
    """Đặt số luồng cho torch và faiss (import trễ để --help chạy nhanh)."""
    import torch
    torch.set_num_threads(n)
    try:
        import faiss
        faiss.omp_set_num_threads(n)
    except ImportError:  # baseline không cần faiss
        pass


class JsonlWriter:
    """Ghi nối (append) từng dòng JSON và in ra stdout, giống script gốc."""

    def __init__(self, path):
        d = os.path.dirname(os.path.abspath(path))
        os.makedirs(d, exist_ok=True)
        self.f = open(path, "a")

    def write(self, row, echo=True):
        s = json.dumps(row)
        self.f.write(s + "\n")
        self.f.flush()
        if echo:
            print(s, flush=True)

    def close(self):
        self.f.close()
