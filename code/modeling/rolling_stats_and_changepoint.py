"""Rolling statistics of the daily z-scores Z[trajectory, day, feature] and an offline single change-point estimate."""
import numpy as np


def roll_mean(x, w):
    """Trailing mean over w days along axis 1 (shorter at the start)."""
    c = np.cumsum(x, 1, dtype=np.float64)
    out = c.copy()
    out[:, w:] = c[:, w:] - c[:, :-w]
    n = np.minimum(np.arange(x.shape[1]) + 1, w)
    return (out / n.reshape((1, -1) + (1,) * (x.ndim - 2))).astype(np.float32)


def roll_median(Z, w):
    """Trailing w-day median (robust to blips shorter than w/2)."""
    from numpy.lib.stride_tricks import sliding_window_view
    R, T, F = Z.shape
    pad = np.concatenate([np.zeros((R, w - 1, F), np.float32), Z], 1)
    out = np.empty_like(Z)
    for i in range(0, R, 50):
        out[i:i + 50] = np.median(sliding_window_view(pad[i:i + 50], w, axis=1), axis=-1)
    return out


def binseg_single(Z, valid, min_seg=14):
    """Offline single change-point (mean shift): returns (gain statistic, estimated change day)."""
    R, T, F = Z.shape
    gain = np.zeros(R, np.float32); cp = np.zeros(R, int)
    for i in range(R):
        z = Z[i, valid[i]]; idx = np.flatnonzero(valid[i])
        n = len(z)
        c = np.cumsum(z, 0)
        k = np.arange(min_seg, n - min_seg)
        left = c[k - 1] / k[:, None]; right = (c[-1] - c[k - 1]) / (n - k)[:, None]
        g = ((left - right) ** 2).mean(1) * k * (n - k) / n
        j = g.argmax()
        gain[i] = g[j]; cp[i] = idx[k[j]]
    return gain, cp
