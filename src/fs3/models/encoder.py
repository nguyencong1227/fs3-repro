"""Encoder TabMlp (pytorch-widedeep 1.2.1).

Checkpoint Pha 1 là toàn bộ đối tượng EncoderDecoderModel được pickle (torch.save(model));
encoder lấy qua thuộc tính `.encoder`.
"""
import torch


def build_tabmlp(tab_preprocessor, cat, cont, hidden=(200, 100), dropout=0.1):
    from pytorch_widedeep.models import TabMlp
    return TabMlp(column_idx=tab_preprocessor.column_idx,
                  cat_embed_input=(tab_preprocessor.cat_embed_input if cat else None),
                  continuous_cols=cont, cont_norm_layer="batchnorm",
                  mlp_hidden_dims=list(hidden), mlp_dropout=dropout)


def load_encoder(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj.encoder if hasattr(obj, "encoder") else obj


@torch.no_grad()
def embed(enc, X, bs=65536):
    import numpy as np
    enc.eval()
    out = [enc(torch.from_numpy(X[i:i + bs])).numpy() for i in range(0, len(X), bs)]
    return np.ascontiguousarray(np.concatenate(out).astype(np.float32))
