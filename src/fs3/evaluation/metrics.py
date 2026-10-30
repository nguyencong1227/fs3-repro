"""Chỉ số: Precision/Recall/F1 macro (bài mục 4.1), thêm F1 weighted, F1 từng lớp, ma trận nhầm lẫn."""
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def macro_prf(y_true, pred):
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, pred, average="macro", zero_division=0)
    return pr, rc, f1


def full_report(y_true, pred, n_classes):
    pr, rc, f1 = macro_prf(y_true, pred)
    _, _, wf, _ = precision_recall_fscore_support(y_true, pred, average="weighted", zero_division=0)
    labels = list(range(n_classes))
    _, _, pcf, _ = precision_recall_fscore_support(y_true, pred, average=None, labels=labels, zero_division=0)
    return dict(precision=pr, recall=rc, f1=f1, pred_counts=np.bincount(pred, minlength=n_classes).tolist(),
                f1_weighted=wf, f1_per_class=pcf.tolist(),
                cm=confusion_matrix(y_true, pred, labels=labels).tolist())
