"""Ridge regression with a dimension-normalized penalty. No prompt parsing."""

import numpy as np


def fit(x, y, alpha=0.1):
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(0)
    scale = x.std(0).clip(min=1e-6)
    z = (x - mu) / scale
    b = y.mean(0)
    d = z.shape[1]
    if len(x) < d:
        w = z.T @ np.linalg.solve(z @ z.T / d + alpha * np.eye(len(z)), y - b) / d
    else:
        w = np.linalg.solve(z.T @ z + alpha * d * np.eye(d), z.T @ (y - b))
    w /= scale[:, None] if w.ndim > 1 else scale
    return w, b - mu @ w


def predict(x, head):
    w, b = head
    return np.asarray(x, dtype=np.float64) @ w + b


def rounded(p):
    return np.rint(p).clip(1, 6).astype(int)


def center(x):
    """x has shape [cases, actual list slots, channels], without padding."""
    x = np.asarray(x, dtype=np.float32)
    return x - np.median(x, axis=1, keepdims=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-x.clip(-30, 30)))


def train(x, y, init=None, steps=300, lr=0.01, standardize=True):
    """Supervise only the sum. x is median-centered, y contains one number per list."""
    n, l, d = x.shape
    y = np.asarray(y, dtype=np.float32)
    scale = x.std((0, 1)).clip(min=1e-6) if standardize else np.ones(d, np.float32)
    x = np.ascontiguousarray(x / scale)
    w = np.zeros(d, np.float32)
    b = np.float32(-2)
    if init is not None:
        w = (init[0] * scale * 2).astype(np.float32)
        b = np.float32(init[1] * 2)
    m = v = 0
    xt = x.reshape(-1, d).T
    for t in range(1, steps + 1):
        p = sigmoid(x @ w + b)
        e = p.sum(1) - y
        g = (2 / n) * e[:, None] * p * (1 - p)
        grad = np.append(xt @ g.ravel(), g.sum())
        m = 0.9 * m + 0.1 * grad
        v = 0.99 * v + 0.01 * grad**2
        step = lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.99**t)) + 1e-7)
        w -= step[:-1]
        b -= step[-1]
    return w / scale, b


def detect(x, head):
    w, b = head
    z = x @ w + b
    return z > 0, np.rint(sigmoid(z).sum(1)).astype(int)


def spectral(x, y, alpha=1.0):
    """Maximize covariance of a squared projection with list count, with ridge penalty."""
    n, l, d = x.shape
    scale = x.std((0, 1)).clip(min=1e-6)
    z = (x.astype(float) / scale).reshape(-1, d)
    C = z.T @ z / len(z)
    M = z.T @ (z * np.repeat(y - y.mean(), l)[:, None]) / len(z)
    R = np.linalg.cholesky(C + np.eye(d) * alpha)
    T = np.linalg.solve(R, M)
    E = np.linalg.solve(R, T.T)
    eig, V = np.linalg.eigh(E)
    w = np.linalg.solve(R.T, V[:, -1])
    a = (z @ w).reshape(n, l)
    if (a**3).mean() < 0:
        w = -w
        a = -a
    sd = a.std()
    a = a / sd
    cuts = np.arange(0, 5, 0.025)
    err = [np.mean(((a > c).sum(1) - y) ** 2) for c in cuts]
    return w / scale / sd, -cuts[np.argmin(err)]
