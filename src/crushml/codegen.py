"""Ready-to-deploy Python and TypeScript (onnxruntime-web) snippet generators."""

from __future__ import annotations


def generate_python_snippet(
    artifact_filename: str,
    backend: str,
    input_shape: list[int],
) -> str:
    """Generate a minimal Python inference script for the compressed model."""
    if backend == "onnx":
        shape_str = ", ".join(str(d) for d in input_shape)
        return f'''"""Minimal CPU/Edge inference using ONNX Runtime."""
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("{artifact_filename}", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

sample = np.zeros(({shape_str}), dtype=np.float32)
outputs = session.run(None, {{input_name: sample}})
print("Prediction:", outputs[0])
'''
    return f'''"""Minimal zero-PyTorch NumPy inference for {artifact_filename}."""
import numpy as np

bundle = np.load("{artifact_filename}", allow_pickle=False)
n_layers = int(bundle["n_layers"])

def predict(x: np.ndarray) -> np.ndarray:
    h = x.astype(np.float32)
    if "scaler_mean" in bundle:
        h = (h - bundle["scaler_mean"]) / np.maximum(bundle["scaler_std"], 1e-6)
    for i in range(n_layers):
        w = bundle[f"w{{i}}"].astype(np.float32)
        if f"w{{i}}_scale" in bundle:
            s = bundle[f"w{{i}}_scale"].astype(np.float32)
            if s.ndim == 1 and w.ndim >= 2 and s.shape[0] == w.shape[0]:
                s = s.reshape((w.shape[0],) + (1,) * (w.ndim - 1))
            w = w * s
        b = bundle[f"b{{i}}"].astype(np.float32)
        h = h @ w + b
        if i < n_layers - 1:
            h = np.maximum(h, 0.0)
    return h
'''


def generate_ts_web_snippet(
    artifact_filename: str,
    input_shape: list[int],
) -> str:
    """Generate a browser/Next.js inference snippet using onnxruntime-web (WebGPU/WASM)."""
    onnx_name = artifact_filename if artifact_filename.endswith(".onnx") else "model_int8.onnx"
    dims = ", ".join(str(d) for d in input_shape)
    total = 1
    for d in input_shape:
        total *= max(int(d), 1)
    return f"""// Drop-in Next.js / Browser inference (WebGPU with WASM fallback)
// npm install onnxruntime-web
import * as ort from "onnxruntime-web";

let sessionPromise: Promise<ort.InferenceSession> | null = null;

export async function getSession(modelUrl = "/{onnx_name}") {{
  if (!sessionPromise) {{
    sessionPromise = ort.InferenceSession.create(modelUrl, {{
      executionProviders: ["webgpu", "wasm"],
    }});
  }}
  return sessionPromise;
}}

export async function predict(features: Float32Array) {{
  const session = await getSession();
  const inputName = session.inputNames[0];
  const tensor = new ort.Tensor("float32", features, [{dims}]); // length = {total}
  const results = await session.run({{ [inputName]: tensor }});
  return results[session.outputNames[0]].data as Float32Array;
}}
"""
