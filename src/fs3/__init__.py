"""fs3 — gói tái hiện bài FS3 (Dina et al., ACSAC 2023).

Ba pha: (1) encoder TabMlp tự giám sát, (2) tinh chỉnh contrastive few-shot,
(3) phân loại k-NN (FAISS) với trọng số sub-sampled W_i = max(1 - sqrt(t/p_i), a).
"""
__version__ = "0.1.0"
