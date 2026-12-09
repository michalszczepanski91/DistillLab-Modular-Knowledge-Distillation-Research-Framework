# Known limitations and open issues

## Methodology
- **Possible teacher/test overlap on Imagenette.** Imagenette images come from ImageNet, and the DeiT-S teacher was
  trained on ImageNet-1k train. We have not checked whether Imagenette's validation images (our test split) are among
  them. The teacher's reference accuracy (99.82 %) may be inflated (*unverified assumption*). See EXPERIMENT_PROTOCOL §4.
- **B and D were trained with different learning rates** (campaigns 2 and 3, each method at its own
  validation-chosen LR). The D − B difference therefore mixes the effect of KD with the effect of the LR.
  Campaign 4 (EXPERIMENT_PROTOCOL §10) uses one LR for both.
- **The first pilot (R2) used a single seed.** Campaigns 2 and 3 use 3 seeds. Differences below about 1 point
  in single-seed results are not interpretable.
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
- Data loading decodes and augments JPEGs on the CPU every epoch (no caching or DALI). With the ImageNet
  augmentation this needs about 12 cores per run to keep a fast GPU busy (measured on Thor's CPU: 641 img/s with
  4 cores, 2,802 with 14). A100 host CPUs have not been measured.
- Pillow 13 refuses the zero-bit posterize that timm's RandAugment can ask for. `distilllab/datasets/imagefolder.py`
  replaces that operation with the black image older Pillow returned. Remove the workaround once timm handles it.
- Timestamps in run ids use the container's clock (UTC). `status.json` uses explicit UTC ISO times.

## Portability and export
- x86_64 images (RTX, A100) are designed but **not verified**: this machine is aarch64 with no x86 emulation.
  Only Thor has run the code on a GPU. On a new machine, run `check_env.py` and the tests first.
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
