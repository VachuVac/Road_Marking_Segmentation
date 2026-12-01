"""Self-checks for metrics and sliding-window inference.  Run: .venv/Scripts/python src/test_metrics.py"""
import numpy as np
import torch
import torch.nn as nn

from metrics import bce_dice, image_metrics, predict_image, summarize


def test_image_metrics():
    lab = np.zeros((100, 100), np.uint8)
    lab[40:60, 10:90] = 1          # GT bar: 20 x 80 = 1600 px
    lab[0:10, 0:10] = 2            # hard negative 100 px
    prob = np.zeros((100, 100), np.float32)
    prob[40:60, 10:50] = 0.9       # half of GT -> TP 800
    prob[0:10, 0:5] = 0.9          # 50 px FP inside hard negative
    r = image_metrics(prob, lab)
    assert (r["tp"], r["fp"], r["fn"]) == (800, 50, 800), r
    assert abs(r["iou"] - 800 / 1650) < 1e-9 and abs(r["recall"] - 0.5) < 1e-9
    assert r["fp_in_hn"] == 50 and abs(r["fp_rate_hn"] - 0.5) < 1e-9
    assert 0 < r["skel_recall"] < 1 and 0 < r["cldice"] < 1
    empty = image_metrics(np.zeros((10, 10), np.float32), np.zeros((10, 10), np.uint8))
    assert np.isnan(empty["iou"])  # nothing to find, nothing predicted


class Echo(nn.Module):
    """Returns a logit map equal to the first input channel, so sliding-window output must reproduce the input."""
    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x[:, :1] * 10 + self.p


def test_predict_image_reassembles():
    img = np.zeros((3, 700, 1100), np.float32)
    img[0, 100:200, 300:900] = 1.0   # bright bar -> sigmoid(10) ~ 1
    img[0, img[0] == 0] = -1.0       # background -> sigmoid(-10) ~ 0
    prob = predict_image(Echo(), img, tile=256, overlap=0.25, batch=3)
    assert prob.shape == (700, 1100)
    assert (prob[100:200, 300:900] > 0.99).all() and (prob[img[0] < 0] < 0.01).all()
    prob2 = predict_image(Echo(), img, tile=256, overlap=0.25, scale=0.5)
    assert prob2.shape == (700, 1100) and prob2[150, 600] > 0.99


def test_ignore():
    lab = np.zeros((50, 50), np.uint8)
    lab[10:20, 10:40] = 1          # 300 px marking
    lab[30:40, 0:50] = 255         # ignore band
    prob = np.zeros((50, 50), np.float32)
    prob[10:20, 10:40] = 0.9
    prob[30:40, 0:50] = 0.9        # predicting inside ignore is not a false positive
    r = image_metrics(prob, lab)
    assert (r["tp"], r["fp"], r["fn"]) == (300, 0, 0), r
    y = torch.from_numpy((lab == 1).astype(np.float32))[None, None]
    v = torch.from_numpy((lab != 255).astype(np.float32))[None, None]
    a, b = torch.randn_like(y), torch.randn_like(y)
    b[v == 1] = a[v == 1]          # differ only inside ignore -> same loss
    assert torch.allclose(bce_dice(a, y, valid=v), bce_dice(b, y, valid=v))
    assert torch.allclose(bce_dice(a, y), bce_dice(a, y, valid=torch.ones_like(y)))


def test_summarize():
    rows = [dict(tp=10, fp=0, fn=10, iou=0.5, precision=1, recall=.5, f1=2/3, fp_in_hn=0, hn_px=0, gt_px=20, place="a"),
            dict(tp=0, fp=5, fn=0, iou=0.0, precision=0, recall=float("nan"), f1=0, fp_in_hn=5, hn_px=10, gt_px=0, place="b")]
    s = summarize(rows, "place")
    assert abs(s["pooled_iou"] - 10 / 25) < 1e-9 and s["fp_px_on_empty_images"] == 5 and s["n_places"] == 2
    assert abs(s["iou_img_mean"] - 0.25) < 1e-9


if __name__ == "__main__":
    for f in (test_image_metrics, test_predict_image_reassembles, test_ignore, test_summarize):
        f(); print("ok", f.__name__)
