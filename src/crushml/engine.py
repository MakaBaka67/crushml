"""Core compression, quantization sweep, and verification engine for crushml."""

from __future__ import annotations

import importlib.util
import json
import pickle
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from crushml.codegen import generate_python_snippet, generate_ts_web_snippet
from crushml.quantize import (
    cosine_similarity_mean,
    dequantize_int8,
    forward_mlp,
    max_abs_diff,
    measure_latency_ms,
    quantize_fp16,
    quantize_int8_symmetric,
)


@dataclass
class CrushConfig:
    """Configuration for a crushml compression sweep."""

    model_path: str = ""
    val_path: str | None = None
    target_col: str | None = None
    input_shape: list[int] = field(default_factory=lambda: [1, 16])
    output_dir: str = ".crushml"
    seed: int = 42
    demo: bool = False
    max_accuracy_drop: float = 0.03


@dataclass
class CrushResult:
    """Structured compression benchmark output."""

    run_id: str
    source_model: str
    backend: str
    recommended_variant: str
    baseline_size_kb: float
    best_size_kb: float
    compression_ratio: float
    variants: list[dict[str, Any]]
    flips: list[dict[str, Any]]
    output_dir: str
    best_artifact_path: str
    python_snippet_path: str
    ts_snippet_path: str
    report_path: str
    results_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _has_onnx_stack() -> bool:
    return all(importlib.util.find_spec(p) is not None for p in ("onnx", "onnxruntime"))


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def _save_npz_bundle(
    path: Path,
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    scales: list[np.ndarray | None] | None,
    mean: np.ndarray | None,
    std: np.ndarray | None,
) -> float:
    payload: dict[str, Any] = {"n_layers": np.asarray(len(weights), dtype=np.int32)}
    if mean is not None and std is not None:
        payload["scaler_mean"] = mean.astype(np.float32)
        payload["scaler_std"] = std.astype(np.float32)
    for i, (w, b) in enumerate(zip(weights, biases, strict=True)):
        payload[f"w{i}"] = w
        payload[f"b{i}"] = b
        if scales is not None and scales[i] is not None:
            payload[f"w{i}_scale"] = scales[i]
    np.savez_compressed(path, **payload)
    return round(path.stat().st_size / 1024.0, 2)


def _extract_sklearn_mlp(
    model_obj: Any,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray | None, np.ndarray | None]:
    """Extract weights, biases, and optional StandardScaler from an MLP pipeline."""
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    est = model_obj
    if isinstance(model_obj, Pipeline):
        for _, step in model_obj.steps[:-1]:
            if isinstance(step, StandardScaler) and hasattr(step, "mean_"):
                mean = step.mean_.astype(np.float32)
                std = step.scale_.astype(np.float32)
        est = model_obj.steps[-1][1]

    if hasattr(est, "coefs_") and hasattr(est, "intercepts_"):
        weights = [w.astype(np.float32) for w in est.coefs_]
        biases = [b.astype(np.float32) for b in est.intercepts_]
        return weights, biases, mean, std
    if hasattr(est, "coef_") and hasattr(est, "intercept_"):
        coef = np.asarray(est.coef_, dtype=np.float32)
        if coef.ndim == 2:
            coef = coef.T
        else:
            coef = coef.reshape(-1, 1)
        bias = np.atleast_1d(np.asarray(est.intercept_, dtype=np.float32))
        return [coef], [bias], mean, std
    raise ValueError(
        f"Unsupported pickled estimator '{type(est).__name__}'. "
        "Supported: MLPClassifier/MLPRegressor, LogisticRegression/Ridge, or .onnx / .pt models."
    )


def _run_numpy_mlp_sweep(
    *,
    run_dir: Path,
    source_label: str,
    weights: list[np.ndarray],
    biases: list[np.ndarray],
    mean: np.ndarray | None,
    std: np.ndarray | None,
    X_val: np.ndarray,
    y_val: np.ndarray,
    baseline_disk_kb: float | None,
    max_accuracy_drop: float,
) -> CrushResult:
    """Sweep FP32, FP16, INT8 per-tensor, and INT8 per-channel quantization."""
    base_probs = forward_mlp(X_val, weights, biases, mean, std)
    base_preds = np.argmax(base_probs, axis=1)
    base_acc = float(accuracy_score(y_val, base_preds))

    fp32_path = run_dir / "model_fp32.npz"
    fp32_npz_kb = _save_npz_bundle(fp32_path, weights, biases, None, mean, std)
    ref_size_kb = baseline_disk_kb if baseline_disk_kb is not None else fp32_npz_kb

    variants: list[dict[str, Any]] = []
    variant_preds: dict[str, np.ndarray] = {}
    variant_probs: dict[str, np.ndarray] = {}
    variant_paths: dict[str, Path] = {}

    def register(
        name: str,
        dtype: str,
        artifact_path: Path,
        size_kb: float,
        eval_w: list[np.ndarray],
        eval_b: list[np.ndarray],
        eval_m: np.ndarray | None,
        eval_s: np.ndarray | None,
    ) -> None:
        lat = measure_latency_ms(
            lambda batch: forward_mlp(batch, eval_w, eval_b, eval_m, eval_s),
            X_val,
        )
        probs = forward_mlp(X_val, eval_w, eval_b, eval_m, eval_s)
        preds = np.argmax(probs, axis=1)
        acc = float(accuracy_score(y_val, preds))
        f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
        flips = int(np.sum(preds != base_preds))
        variants.append(
            {
                "variant": name,
                "dtype": dtype,
                "size_kb": size_kb,
                "size_reduction_pct": round((1.0 - (size_kb / max(ref_size_kb, 1e-6))) * 100.0, 2),
                "accuracy": round(acc, 5),
                "accuracy_delta": round(acc - base_acc, 5),
                "f1_macro": round(f1, 5),
                "cosine_sim": cosine_similarity_mean(base_probs, probs),
                "max_abs_diff": max_abs_diff(base_probs, probs),
                "flipped_samples": flips,
                "p50_ms": lat["p50_ms"],
                "p95_ms": lat["p95_ms"],
                "artifact": str(artifact_path),
            }
        )
        variant_preds[name] = preds
        variant_probs[name] = probs
        variant_paths[name] = artifact_path

    # 1. FP32 baseline
    register("fp32_baseline", "float32", fp32_path, ref_size_kb, weights, biases, mean, std)

    # 2. FP16
    w_fp16 = [quantize_fp16(w) for w in weights]
    b_fp16 = [quantize_fp16(b) for b in biases]
    m_fp16 = quantize_fp16(mean) if mean is not None else None
    s_fp16 = quantize_fp16(std) if std is not None else None
    fp16_path = run_dir / "model_fp16.npz"
    fp16_kb = _save_npz_bundle(fp16_path, w_fp16, b_fp16, None, m_fp16, s_fp16)
    register(
        "fp16",
        "float16",
        fp16_path,
        fp16_kb,
        [w.astype(np.float32) for w in w_fp16],
        [b.astype(np.float32) for b in b_fp16],
        m_fp16.astype(np.float32) if m_fp16 is not None else None,
        s_fp16.astype(np.float32) if s_fp16 is not None else None,
    )

    # 3. INT8 per-tensor & 4. INT8 per-channel
    for mode_name, per_ch in [("int8_tensor", False), ("int8_channel", True)]:
        q_weights: list[np.ndarray] = []
        scales: list[np.ndarray | None] = []
        dq_weights: list[np.ndarray] = []
        for w in weights:
            qw, sc = quantize_int8_symmetric(w, per_channel=per_ch)
            q_weights.append(qw)
            scales.append(sc)
            dq_weights.append(dequantize_int8(qw, sc))
        out_path = run_dir / f"model_{mode_name}.npz"
        kb = _save_npz_bundle(
            out_path, q_weights, [quantize_fp16(b) for b in biases], scales, mean, std
        )
        register(
            mode_name,
            "int8",
            out_path,
            kb,
            dq_weights,
            [quantize_fp16(b).astype(np.float32) for b in biases],
            mean,
            std,
        )

    # Pick smallest variant that stays within max_accuracy_drop
    eligible = [v for v in variants if (base_acc - v["accuracy"]) <= max_accuracy_drop]
    best = min(eligible, key=lambda v: (v["size_kb"], v["p50_ms"])) if eligible else variants[0]
    best_name = best["variant"]
    best_path = variant_paths[best_name]

    # Record sample flips for the recommended variant (or most aggressive int8)
    inspect_name = best_name if best_name != "fp32_baseline" else "int8_channel"
    insp_preds = variant_preds[inspect_name]
    insp_probs = variant_probs[inspect_name]
    flips_detail: list[dict[str, Any]] = []
    for i in range(len(X_val)):
        if int(insp_preds[i]) != int(base_preds[i]):
            flips_detail.append(
                {
                    "sample_id": int(i),
                    "true_label": int(y_val[i]),
                    "baseline_pred": int(base_preds[i]),
                    "compressed_pred": int(insp_preds[i]),
                    "baseline_conf": round(float(np.max(base_probs[i])), 4),
                    "compressed_conf": round(float(np.max(insp_probs[i])), 4),
                    "variant": inspect_name,
                }
            )
        if len(flips_detail) >= 30:
            break

    py_path = run_dir / "infer.py"
    ts_path = run_dir / "infer.ts"
    shape = [1, int(X_val.shape[1])]
    py_path.write_text(generate_python_snippet(best_path.name, "numpy", shape), encoding="utf-8")
    ts_path.write_text(generate_ts_web_snippet(best_path.name, shape), encoding="utf-8")

    return _finalize_crush(
        run_dir=run_dir,
        source_model=source_label,
        backend="numpy-quant",
        recommended_variant=best_name,
        baseline_size_kb=ref_size_kb,
        best_size_kb=best["size_kb"],
        variants=variants,
        flips=flips_detail,
        best_artifact_path=best_path,
        python_snippet_path=py_path,
        ts_snippet_path=ts_path,
    )


def _run_onnx_sweep(config: CrushConfig, run_dir: Path, onnx_path: Path) -> CrushResult:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    base_onnx = run_dir / "model_fp32.onnx"
    shutil.copy2(onnx_path, base_onnx)
    ref_kb = round(base_onnx.stat().st_size / 1024.0, 2)

    dyn_int8 = run_dir / "model_int8_dynamic.onnx"
    quantize_dynamic(str(base_onnx), str(dyn_int8), weight_type=QuantType.QInt8)

    sess_fp32 = ort.InferenceSession(str(base_onnx), providers=["CPUExecutionProvider"])
    in_meta = sess_fp32.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in in_meta.shape] or config.input_shape
    rng = np.random.default_rng(config.seed)
    x_probe = rng.standard_normal(shape, dtype=np.float32)

    base_out = np.asarray(sess_fp32.run(None, {in_meta.name: x_probe})[0])

    variants: list[dict[str, Any]] = []
    for name, path, dtype in [
        ("fp32_baseline", base_onnx, "float32"),
        ("int8_dynamic", dyn_int8, "int8"),
    ]:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        lat = measure_latency_ms(lambda b, s=sess: s.run(None, {in_meta.name: b})[0], x_probe)
        out = np.asarray(sess.run(None, {in_meta.name: x_probe})[0])
        kb = round(path.stat().st_size / 1024.0, 2)
        variants.append(
            {
                "variant": name,
                "dtype": dtype,
                "size_kb": kb,
                "size_reduction_pct": round((1.0 - kb / max(ref_kb, 1e-6)) * 100.0, 2),
                "accuracy": None,
                "accuracy_delta": None,
                "f1_macro": None,
                "cosine_sim": cosine_similarity_mean(base_out, out),
                "max_abs_diff": max_abs_diff(base_out, out),
                "flipped_samples": 0,
                "p50_ms": lat["p50_ms"],
                "p95_ms": lat["p95_ms"],
                "artifact": str(path),
            }
        )

    best = min(variants, key=lambda v: v["size_kb"])
    best_path = Path(best["artifact"])
    py_path = run_dir / "infer.py"
    ts_path = run_dir / "infer.ts"
    py_path.write_text(generate_python_snippet(best_path.name, "onnx", shape), encoding="utf-8")
    ts_path.write_text(generate_ts_web_snippet(best_path.name, shape), encoding="utf-8")

    return _finalize_crush(
        run_dir=run_dir,
        source_model=str(onnx_path),
        backend="onnxruntime",
        recommended_variant=best["variant"],
        baseline_size_kb=ref_kb,
        best_size_kb=best["size_kb"],
        variants=variants,
        flips=[],
        best_artifact_path=best_path,
        python_snippet_path=py_path,
        ts_snippet_path=ts_path,
    )


def _finalize_crush(
    *,
    run_dir: Path,
    source_model: str,
    backend: str,
    recommended_variant: str,
    baseline_size_kb: float,
    best_size_kb: float,
    variants: list[dict[str, Any]],
    flips: list[dict[str, Any]],
    best_artifact_path: Path,
    python_snippet_path: Path,
    ts_snippet_path: Path,
) -> CrushResult:
    ratio = round(baseline_size_kb / max(best_size_kb, 1e-6), 2)
    results_path = run_dir / "results.json"
    report_path = run_dir / "report.md"

    result = CrushResult(
        run_id=run_dir.name,
        source_model=source_model,
        backend=backend,
        recommended_variant=recommended_variant,
        baseline_size_kb=baseline_size_kb,
        best_size_kb=best_size_kb,
        compression_ratio=ratio,
        variants=variants,
        flips=flips,
        output_dir=str(run_dir),
        best_artifact_path=str(best_artifact_path),
        python_snippet_path=str(python_snippet_path),
        ts_snippet_path=str(ts_snippet_path),
        report_path=str(report_path),
        results_path=str(results_path),
    )

    results_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    lines = [
        f"# crushml Compression Report ({result.run_id})",
        "",
        f"- **Source:** `{source_model}` (`{backend}`)",
        f"- **Recommended Variant:** `{recommended_variant}`",
        (
            f"- **Size:** `{baseline_size_kb:.2f} KB` -> "
            f"`{best_size_kb:.2f} KB` (**{ratio}x smaller**)"
        ),
        "",
        "## Variant Matrix",
        "",
        (
            "| Variant | DType | Size (KB) | Saved | Accuracy | Delta | "
            "Cosine Sim | Flips | p50 (ms) |"
        ),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v in variants:
        acc = f"{v['accuracy']:.4f}" if v["accuracy"] is not None else "n/a"
        delta = f"{v['accuracy_delta']:+.4f}" if v["accuracy_delta"] is not None else "n/a"
        lines.append(
            f"| `{v['variant']}` | `{v['dtype']}` | {v['size_kb']:.2f} | "
            f"{v['size_reduction_pct']:.1f}% | {acc} | {delta} | "
            f"{v['cosine_sim']:.5f} | {v['flipped_samples']} | {v['p50_ms']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Generated Artifacts",
            f"- Artifact: `{best_artifact_path}`",
            f"- Python Inference: `{python_snippet_path}`",
            f"- TypeScript (`onnxruntime-web`): `{ts_snippet_path}`",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return result


def run_crush(config: CrushConfig) -> CrushResult:
    """Compress and benchmark a model checkpoint or run the built-in demo."""
    run_id = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(config.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    if config.demo:
        X, y = make_classification(
            n_samples=800,
            n_features=24,
            n_informative=14,
            n_redundant=4,
            n_classes=3,
            random_state=config.seed,
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.3, random_state=config.seed, stratify=y
        )
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(256, 128, 64), max_iter=250, random_state=config.seed
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        demo_pkl = run_dir / "demo_mlp.pkl"
        with demo_pkl.open("wb") as f:
            pickle.dump(pipe, f)
        base_kb = round(demo_pkl.stat().st_size / 1024.0, 2)
        weights, biases, mean, std = _extract_sklearn_mlp(pipe)
        return _run_numpy_mlp_sweep(
            run_dir=run_dir,
            source_label="demo_mlp (256-128-64)",
            weights=weights,
            biases=biases,
            mean=mean,
            std=std,
            X_val=X_val.astype(np.float32),
            y_val=y_val,
            baseline_disk_kb=base_kb,
            max_accuracy_drop=config.max_accuracy_drop,
        )

    model_path = Path(config.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    suffix = model_path.suffix.lower()
    if suffix == ".onnx":
        if not _has_onnx_stack():
            raise RuntimeError(
                "ONNX files require `onnx` and `onnxruntime`: pip install 'crushml[onnx]'"
            )
        return _run_onnx_sweep(config, run_dir, model_path)

    if suffix in {".pt", ".pth"}:
        if not (_has_torch() and _has_onnx_stack()):
            raise RuntimeError(
                "PyTorch checkpoints require `torch`, `onnx`, and `onnxruntime`: "
                "pip install 'crushml[torch]'"
            )
        import torch

        loaded = torch.jit.load(str(model_path), map_location="cpu")
        loaded.eval()
        dummy = torch.randn(*config.input_shape)
        exported_onnx = run_dir / "exported.onnx"
        torch.onnx.export(loaded, dummy, str(exported_onnx), opset_version=17)
        return _run_onnx_sweep(config, run_dir, exported_onnx)

    if suffix in {".pkl", ".pickle"}:
        with model_path.open("rb") as f:
            obj = pickle.load(f)
        weights, biases, mean, std = _extract_sklearn_mlp(obj)
        in_dim = weights[0].shape[0]
        rng = np.random.default_rng(config.seed)
        X_val = rng.standard_normal((200, in_dim), dtype=np.float32)
        probs = forward_mlp(X_val, weights, biases, mean, std)
        y_val = np.argmax(probs, axis=1)
        base_kb = round(model_path.stat().st_size / 1024.0, 2)
        return _run_numpy_mlp_sweep(
            run_dir=run_dir,
            source_label=str(model_path),
            weights=weights,
            biases=biases,
            mean=mean,
            std=std,
            X_val=X_val,
            y_val=y_val,
            baseline_disk_kb=base_kb,
            max_accuracy_drop=config.max_accuracy_drop,
        )

    raise ValueError(f"Unsupported model extension '{suffix}'. Expected .onnx, .pt/.pth, or .pkl.")
