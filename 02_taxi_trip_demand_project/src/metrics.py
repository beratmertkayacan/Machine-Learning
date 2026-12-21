import numpy as np


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def wape(y_true, y_pred):
    # Toplam mutlak hata / toplam gerçek yolculuk. 0.20 = toplamda %20 yanılma
    return float(np.sum(np.abs(y_true - y_pred)) / np.sum(y_true))
