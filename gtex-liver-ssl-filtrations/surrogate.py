"""Seam-free surrogate null (spec: "The null", candidate 3; used because no exact-composition null passed the gate).

Multichannel iterative amplitude-adjusted Fourier transform (IAAFT; Schreiber & Schmitz 1996, 2000), per tissue piece:
the piece's tiles are a field on its bounding box (channel means removed, zero outside the tissue, IAAFT_PAD tiles of
zero padding against wrap-around). The surrogate keeps
- each channel's values inside the piece exactly (rank remapping as the last step), and
- approximately each channel's power spectrum (spatial autocorrelation) and the cross-spectra between channels: one
  random phase field is added to the phases of every channel, and each spectrum step rotates all channels by one
  common phase per frequency (the multivariate IAAFT step), so phase differences between channels stay.
It does not keep the multiset of tile vectors (only per-channel marginals): the pointwise argument of null 1 is lost,
so the values-only control is trained on the same objective (spec).

iaaft(x, pos, piece, n_iter, rng) -> surrogate features, same shape as x. n_iter = 1 is phase randomisation plus one
rank remapping (AAFT-like); more iterations match the spectra more closely. Pieces under 4 tiles stay as they are.
"""
from __future__ import annotations

import numpy as np
from scipy import fft

import ssl_config as c


def _remap(field: np.ndarray, m: np.ndarray, ranked: np.ndarray) -> np.ndarray:
    """Inside the mask, give each channel the original values in the rank order of the field; zero outside."""
    out = np.zeros_like(field)
    v = field[:, m]                                   # (C, n)
    order = np.argsort(v, axis=1, kind="stable")
    vals = np.empty_like(v)
    np.put_along_axis(vals, order, ranked, axis=1)
    out[:, m] = vals
    return out


def _piece(z: np.ndarray, q: np.ndarray, n_iter: int, rng) -> np.ndarray:
    """z (n, C) centred features of one piece at grid positions q (n, 2) -> surrogate (n, C)."""
    pad = c.IAAFT_PAD
    H, W = q.max(0) + 1 + 2 * pad
    m = np.zeros((H, W), bool)
    m[q[:, 0] + pad, q[:, 1] + pad] = True
    f = np.zeros((z.shape[1], H, W))
    f[:, q[:, 0] + pad, q[:, 1] + pad] = z.T
    # tiles sit in the mask in the order of q; the field's masked values come in row-major order
    idx = np.zeros((H, W), np.int64)
    idx[q[:, 0] + pad, q[:, 1] + pad] = np.arange(len(q))
    ranked = np.sort(f[:, m], axis=1)
    S = fft.rfft2(f, workers=1)
    amp, phase = np.abs(S), np.angle(S)
    theta = np.angle(fft.rfft2(rng.normal(size=(H, W))))
    s = fft.irfft2(amp * np.exp(1j * (phase + theta)), s=(H, W))
    s = _remap(s, m, ranked)
    for _ in range(n_iter - 1):
        G = fft.rfft2(s)
        alpha = np.angle((G * amp * np.exp(-1j * phase)).sum(0))
        s = fft.irfft2(amp * np.exp(1j * (phase + alpha)), s=(H, W))
        s = _remap(s, m, ranked)
    out = np.empty_like(z)
    out[idx[m]] = s[:, m].T
    return out


def iaaft(x: np.ndarray, pos: np.ndarray, piece: np.ndarray, n_iter: int, rng) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    pos, piece = np.asarray(pos), np.asarray(piece)
    y = x.copy()
    for p in np.unique(piece):
        k = np.flatnonzero(piece == p)
        if len(k) < 4:
            continue
        mu = x[k].mean(0)
        y[k] = _piece(x[k] - mu, pos[k] - pos[k].min(0), n_iter, rng) + mu
    return y
