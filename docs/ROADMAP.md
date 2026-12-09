# Roadmap

Status legend: ✅ done and validated · 🟡 partly done · ⬜ not started

## M0 Environment and project design ✅
Docker environment (Thor, PyTorch 2.14.1+cu130, timm 1.0.31), package structure, interfaces, documentation.

## M1 Configurable Vision Transformers ✅
Teacher loading with provenance. Configurable student. Architecture validation. Initialization strategies with
transfer reports. Bit-exact equivalence of Student-12 and the teacher (pretrained DeiT-S, fp32).

## M2 Initial KD framework ✅
CE and logit KD objectives (registry). Dataset registry (synthetic, imagefolder, imagenette, imagenet1k) with a fixed
split protocol. Generic engine (bf16/fp16, accumulation, clipping, cosine and warmup). Best and last checkpoints.
Exact resume. Run tracking and provenance. Evaluation, complexity and benchmarking. Aggregation.

## M3 Controlled experimental campaign 🟡
- ✅ Sweep generator (depth {12, 8, 6, 4} × conditions A–D), shared recipe, campaign runner, aggregation.
- ✅ Single-seed pilot on Imagenette, 16/16 runs completed (RESULTS.md §R2). Found: shared LR hurts teacher-initialized students.
- ✅ Campaign 3: DeiT-Tiny width (192 ch), depths 8/6/4 × A–D × seeds 1–3, 36 runs (EXPERIMENT_PROTOCOL.md §9; RESULTS.md §R9).
- ✅ ImageNet-1k evaluation (validation split only, on Thor; RESULTS.md §R10): teachers DeiT-Tiny/Small, students pruned to 8/6/4 blocks
  without fine-tuning (`scripts/prepare_imagenet.py`, `configs/experiments/imagenet1k_eval/`).
- ⏳ ImageNet-1k fine-tuning of B/D students (1000-class heads) on an A100.
- ✅ Campaign 2, stage 2: 16 conditions × seeds {1, 2, 3} with the chosen LRs (48 runs, 2026-12-07/08, 6 h 42 min; RESULTS.md §R6).
- ✅ Campaign 2, stage 1: learning-rate selection per condition (24 runs, 2026-12-07; chosen A 1.25e-4, B 7.5e-5, C 2.5e-4, D 2.5e-4; RESEARCH_LOG).
- ⬜ ImageNet-1k campaign. Needs the dataset and approval for the budget. *Estimate*: about 300 epochs ×
  1.28 M images per run, at the measured ~400–900 img/s training throughput on Thor, is 5–11 days per run.
  A discrete-GPU server is needed for a full sweep.

## M4 Intermediate representation distillation ⬜
1. Hidden-state requests (adapter support done and tested), CLS and patch-token selection.
2. A `feature_mse` / `feature_cosine` objective with its own `layer_mapping` (uniform, explicit or last) and token
   selection (cls, patches, all).
3. Alignment modules (linear projection) owned by the objective. Test that they are optimized, checkpointed and counted.
4. Condition E in the sweep, validated on synthetic data, then a pilot.

## M5 Research expansion ⬜
Attention-map and attention-relation distillation (MiniLM style), token-similarity and relational KD,
dynamic layer matching, width reduction, multi-teacher and cross-architecture KD (CNN ↔ ViT adapters),
interactions with pruning and quantization.

## M6 Hardware-aware evaluation 🟡
- ✅ Hardware-neutral docker profiles (cu130, cu126), GPU and bf16 checks, `check_env.py`, aggregation per hardware
  (docs/HARDWARE.md). Validated on Thor. RTX and A100 not verified yet.
- ✅ ONNX export (fp32, opset 18, dynamic batch) with verification against PyTorch and onnxruntime test accuracy,
  as a shareable bundle (`scripts/export_onnx.py`).
- ⬜ Replication of the pilot on an A100 and an RTX GPU (tests, `check_env`, then the 16 runs). Compare within seed noise.
- ⬜ TensorRT engines (fp16, int8, fp8 on Thor). Latency, memory and throughput on Jetson AGX Orin
and Thor. Energy from the board power rails (tegrastats / INA sensors). Accuracy–latency–energy Pareto fronts.
