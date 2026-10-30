"""Tiền xử lý FS3: TabPreprocessor (pytorch-widedeep) + mã hoá cổng.

prep='faithful' : y hệt code tác giả — TabPreprocessor.fit_transform riêng trên TỪNG tập
                  (tập few-shot, valtest, train, test); cột cổng LabelEncode riêng từng tập.
prep='fit_once' : TabPreprocessor fit một lần trên toàn bộ train rồi áp cho mọi tập; cột cổng dùng
                  một bảng mã chung (không chứa nhãn) trên hợp ba tập. le_perset=True: vẫn
                  LabelEncode cổng riêng từng tập (kiểu tác giả) dù TabPreprocessor fit một lần.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def make_tab_preprocessor(cat, cont):
    from pytorch_widedeep.preprocessing import TabPreprocessor
    return TabPreprocessor(cat_embed_cols=(cat or None), continuous_cols=cont)  # cat có thể rỗng (biến thể bỏ cột)


class FS3Preprocessor:
    def __init__(self, train, valtest, test, cat, cont, prep="faithful", port_cols=(), le_perset=False):
        self.cat, self.cont, self.prep, self.le_perset = cat, cont, prep, le_perset
        self.port_cols = list(port_cols or [])
        self.port_map = {}
        if self.port_cols and prep == "fit_once":
            for c in self.port_cols:
                self.port_map[c] = LabelEncoder().fit(pd.concat([train[c], valtest[c], test[c]]).astype(str))
        self.tp_global = None
        if prep == "fit_once":
            self.tp_global = make_tab_preprocessor(cat, cont).fit(self.port_encode(train))

    def port_encode(self, df):
        df = df.copy()
        for c in self.port_cols:
            if self.prep == "faithful" or self.le_perset:
                df[c] = LabelEncoder().fit_transform(df[c])
            else:
                df[c] = self.port_map[c].transform(df[c].astype(str))
        return df

    def __call__(self, df, encode_ports=True):
        d = self.port_encode(df) if (encode_ports or self.prep == "fit_once") else df
        if self.prep == "faithful":
            return make_tab_preprocessor(self.cat, self.cont).fit_transform(d).astype(np.float32)
        return self.tp_global.transform(d).astype(np.float32)
