import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def species_roc_auc(y_true, y_score, labels):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.ndim != 2 or y_true.shape != y_score.shape or y_true.shape[1] != len(labels):
        raise ValueError("Размеры меток, предсказаний и списка видов должны совпадать")
    if not np.isin(y_true, [0, 1]).all() or not np.isfinite(y_score).all():
        raise ValueError("Нужны бинарные метки и конечные предсказания")
    positives = y_true.sum(axis=0)
    valid = positives > 0
    if not valid.any():
        raise ValueError("Нет видов с положительными примерами")
    if np.any(positives[valid] == len(y_true)):
        raise ValueError("ROC-AUC не определён для вида без отрицательных примеров")
    scores = pd.Series(np.nan, index=labels, name="roc_auc", dtype=float)
    for index in np.flatnonzero(valid):
        scores.iloc[index] = roc_auc_score(y_true[:, index], y_score[:, index])
    return scores


def macro_roc_auc(y_true, y_score, labels):
    return float(species_roc_auc(y_true, y_score, labels).mean())
