# Known limitations and open issues

## Methodology
- **Possible teacher/test overlap on Imagenette.** Imagenette images come from ImageNet, and the DeiT-S teacher was
  trained on ImageNet-1k train. We have not checked whether Imagenette's validation images (our test split) are among
  them. The teacher's reference accuracy (99.82 %) may be inflated (*unverified assumption*). See EXPERIMENT_PROTOCOL §4.
- **One shared learning rate for random and teacher initialization.** Controlled, but possibly unfavourable to one
  of the two. No LR sweep yet.
- **The pilot uses a single seed.** All pilot results are preliminary. Variability is not yet quantified.
- **Imagenette is small (8.5k training images) and easy.** Absolute accuracies of randomly initialized ViTs are low
  in this regime, and conclusions may not transfer to ImageNet-1k.

## Implementation
- Resume works only at epoch boundaries. A run interrupted mid-epoch loses that epoch's progress.
- GPU runs are not bit-reproducible unless `experiment.deterministic: true` (not tested on the GPU). CPU
  reproducibility is tested and bit-exact.
- Single-process, single-GPU only. Not tested with DDP; the design assumptions are in ARCHITECTURE.md.
- `teacher.frozen: false` (online or mutual distillation) is rejected.
- Attention-map extraction raises `NotImplementedError`. Feature objectives (Phase 2) do not exist yet.
  Hidden-state extraction exists and is tested.
- Teacher providers: only timm. A local `teacher.checkpoint` must match a timm architecture.
- Weight transfer understands timm ViT parameter names only (`blocks.N.*`, `patch_embed`, `cls_token`,
  `pos_embed`, `norm`, `head`). No position-embedding interpolation (a different resolution or patch size is an
  incompatibility, reported or refused).
- A tensor that is shape-compatible is transferred even when another tensor of the same module is not. Example:
  in a width change, `head.bias` (shape [classes]) is transferred while `head.weight` stays random. This is
  reported in `init_report.json`, but it is a per-tensor policy, not a per-module one.
- Data loading decodes JPEGs on the CPU every epoch (no caching or DALI). The KD runs at depth 12 reached about
  385 img/s on Thor. Whether decoding limits that speed has not been profiled.
- Timestamps in run ids use the container's clock (UTC). `status.json` uses explicit UTC ISO times.

## Portability and export
- x86_64 images (RTX, A100) are designed but **not verified**: this machine is aarch64 with no x86 emulation.
  Only Thor has run the code on a GPU.
- Results from different GPUs are not bit-identical (kernels, TF32). The aggregation keeps them apart (docs/HARDWARE.md).
- ONNX models are fp32 only. They have been verified with onnxruntime on the CPU; ORT-CUDA and TensorRT have not been tested.
  Attention is exported from SDPA. Older runtimes without opset 18 support cannot load them.
- Accuracies in `final_metrics.json` were measured in bf16 on the GPU, and ONNX accuracies in fp32 on the CPU.
  They can differ by a few test images.

## Measurement
- MACs count matmul, conv and attention only (see protocol). Element-wise operations are excluded.
- Peak memory is the PyTorch allocator peak, not process RSS. On Jetson, GPU and CPU share memory.
- Latency is eager PyTorch only. TensorRT or `torch.compile` numbers will differ (M6).
- Benchmarks in `final_metrics.json` run right after training, in the same process. Background load on the board
  (the desktop session, the data loader shutting down) may add noise. For publication numbers, use the standalone
  `scripts/benchmark.py` on an idle board, with a fixed power mode (`nvpmodel`), and record that mode.
  The power mode is not recorded automatically yet.
