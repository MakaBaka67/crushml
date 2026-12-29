# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-12-29

### Added
- Multi-precision compression sweep (`FP32`, `FP16`, `INT8` per-tensor & per-channel) with cosine similarity, accuracy delta, `p50`/`p95` latency, and flip tracking.
- Native NumPy/scikit-learn `.pkl` support (seamless handoff from `siftml`), plus optional `.onnx` and `.pt`/`.pth` backends.
- Ready-to-deploy `infer.py` and `infer.ts` (`onnxruntime-web` WebGPU/WASM) code generation.
- FastAPI + interactive SVG Pareto Frontier local studio (`--ui` and `crushml ui`).
