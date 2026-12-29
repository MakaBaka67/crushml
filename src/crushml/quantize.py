"""Quantization primitives, numerical drift metrics, and latency profiling."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np


def quantize_fp16(arr: np.ndarray) -> np.ndarray:
    """Cast floating-point weights to IEEE 754 float16."""
    return arr.astype(np.float16)


def quantize_int8_symmetric(
    arr: np.ndarray,
    per_channel: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a tensor to signed int8 with per-tensor or per-channel scales."""
    f = arr.astype(np.float32)
    if per_channel and f.ndim >= 2:
        axes = tuple(range(1, f.ndim))
        max_abs = np.max(np.abs(f), axis=axes, keepdims=True)
    else:
        max_abs = np.asarray(np.max(np.abs(f)), dtype=np.float32)
    scale = np.where(max_abs > 1e-8, max_abs / 127.0, np.float32(1.0)).astype(np.float32)
    q = np.clip(np.round(f / scale), -127, 127).astype(np.int8)
    return q, scale.squeeze()


def dequantize_int8(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Dequantize signed int8 weights back to float32 using stored scale(s)."""
    s = np.asarray(scale, dtype=np.float32)
    if s.ndim == 1 and q.ndim >= 2 and s.shape[0] == q.shape[0]:
        shape = (q.shape[0],) + (1,) * (q.ndim - 1)
        s = s.reshape(shape)
    return q.astype(np.float32) * s


def cosine_similarity_mean(a: np.ndarray, b: np.ndarray) -> float:
    """Compute mean row-wise cosine similarity between baseline and compressed outputs."""
    a2 = a.reshape(a.shape[0], -1).astype(np.float64)
    b2 = b.reshape(b.shape[0], -1).astype(np.float64)
    na = np.linalg.norm(a2, axis=1)
    nb = np.linalg.norm(b2, axis=1)
    denom = np.maximum(na * nb, 1e-12)
    sims = np.sum(a2 * b2, axis=1) / denom
    return round(float(np.mean(sims)), 6)


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Compute maximum absolute output drift."""
    return round(float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))), 6)


def measure_latency_ms(
    fn: Callable[[np.ndarray], Any],
    batch: np.ndarray,
    runs: int = 16,
) -> dict[str, float]:
    """Measure per-sample p50 and p95 inference latency in milliseconds."""
    fn(batch)
    n = max(int(batch.shape[0]), 1)
    samples: list[float] = []
    for _ in range(max(runs, 4)):
        t0 = time.perf_counter()
        fn(batch)
        samples.append(((time.perf_counter() - t0) * 1000.0) / n)
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def forward_mlp(
    x: np.ndarray,
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> np.ndarray:
    """Execute a pure-NumPy ReLU MLP forward pass returning logits/probabilities."""
    h = x.astype(np.float32)
    if mean is not None and std is not None:
        h = (h - mean.astype(np.float32)) / np.maximum(std.astype(np.float32), 1e-6)
    for idx, (w, b) in enumerate(zip(weights, biases, strict=True)):
        h = h @ w.astype(np.float32) + b.astype(np.float32)
        if idx < len(weights) - 1:
            h = np.maximum(h, 0.0)
    # Softmax for stability if multiclass (>1 output)
    if h.ndim == 2 and h.shape[1] > 1:
        shifted = h - np.max(h, axis=1, keepdims=True)
        exp_h = np.exp(shifted)
        return exp_h / np.sum(exp_h, axis=1, keepdims=True)
    return h
