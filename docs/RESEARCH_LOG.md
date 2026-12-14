# Research log

Chronological and factual. Every result cites a run directory or artifact under `experiments/`.

---

## 2026-12-07: M0–M2 foundation, first pilot

### Environment (measured)
- Board: NVIDIA Jetson AGX Thor ("NVIDIA Thor", sm_110, 20 SMs), L4T R39.2.1, driver 595.78 (CUDA 13.2 driver API),
  122 GB unified memory, 14 CPU cores, 580 GB free disk.
- The host has no PyTorch, no pip and no `ensurepip`. The maintainer prefers working in Docker. The project image
  `distilllab:latest` (`docker/Dockerfile`) is `python:3.12-slim-bookworm` plus torch 2.14.1+cu130 and
  torchvision 0.29.1+cu130 (download.pytorch.org, aarch64 SBSA wheels) and timm 1.0.31. CUDA and bf16 autocast work
  in the container with `--runtime nvidia`.
- **Decision:** Docker with pinned wheels rather than the existing vLLM or NGC images. The image is small and
  pinned, and the same PyTorch build was first validated natively. That temporary host virtual environment was
  removed after switching to Docker.

### Teacher (measured)
- `timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True)`. HF hub `timm/deit_small_patch16_224.fb_in1k`,
  original URL `https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth`, license Apache-2.0.
  Preprocessing: bicubic, crop_pct 0.9, ImageNet mean and std. Architecture: depth 12, embed 384, 6 heads, MLP 1536,
  patch 16, 224 px, class token, no distillation token, LayerNorm eps 1e-6, 22,050,664 parameters, 4.599 GMACs.
- state_dict sha256 (DistillLab convention: sorted keys, fp32 bytes):
  `850f15a763bc2bf4818efbb6647aed585e516e2a59f66b4bd2ce7432f4c10976`.
- The configurable Student-12, initialized with all teacher weights, reproduces the teacher **bit-exactly** in fp32
  (max abs diff 0, 8 random inputs). Test: `test_depth12_equivalence_pretrained_deit_small`.

### Dataset (measured)
- Imagenette `imagenette2-320.tgz`, sha256 `569b4497c98db6dd29f335d1f109cf315fe127053cedf69010d047f0188e158c`.
  9,469 train and 3,925 val images, 10 wnid folders.
- Splits: 8,522 train, 947 val (stratified 10 % hold-out, split_seed 0), 3,925 test (official val).
- Imagenette → ImageNet indices: `[0, 217, 482, 491, 497, 566, 569, 571, 574, 701]`. Lesson: a wnid recalled from
  memory for "parachute" (n03888605) was wrong. That wnid is "parallel bars". The real folder is n03888257 → 701.
  The mapping is therefore always derived from the folder names.
- Teacher restricted to the 10 classes: **val top-1 99.79 %, test top-1 99.82 %** (3,918 / 3,925), the same in fp32
  and bf16. Artifacts: `experiments/_reference/teacher_deit_small_imagenette10_{fp32,bf16}.json`.
  Caveat: possible overlap between ImageNet-train and Imagenette (KNOWN_LIMITATIONS.md).

### Framework validation (measured)
- Test suite: 74 tests pass in Docker (CPU, ~40 s), including the pretrained equivalence. They cover config
  validation and rejection, student construction at depths 12/8/6/4 (parameter counts equal the closed form),
  MAC counter equals the analytic ViT formula, exact block transfer for every strategy, class-subset head transfer,
  incompatible-width refusal, KD values against hand-computed and float64 references and the analytic gradient,
  frozen teacher (no gradients, no updates, eval mode kept), overfitting of 32 random-label samples (100 %),
  supervised learning, KD without labels (a randomly initialized student reaches ≥ 90 % agreement with a trained
  tiny teacher and ≥ 85 % accuracy without seeing a label), bit-exact resume after an interruption at epoch 2
  of 4 (with dropout and stochastic depth), bit-exact rerun from the stored resolved config, and failed-run recording.
- Lesson: KD against a *randomly initialized* teacher is a weak test. Its soft outputs are nearly uniform
  (KL ≈ 0.006) and its argmax collapses onto one class. It was replaced by a supervised-trained tiny teacher loaded
  through `teacher.checkpoint`.
- Smoke test: `experiments/smoke_synthetic_kd/20261207-105111_s0_cbfcc9` (CPU, completed).

### Throughput (measured, Thor, bf16)
- Student-12 / DeiT-S inference, eager PyTorch: 2.84 ms at batch 1 (352 img/s), 2,428 img/s at batch 64,
  2,032 img/s at batch 128.
- Training, depth 12, KD (teacher forward included), batch 128: 385 img/s, 21.9 s per epoch
  (`experiments/_timing/imagenette_d12_D_teacherinit_logit_kd/20261207-105930_s0_e2c3c9`, one epoch, not a result).
- Training, depth 6, supervised: ~910 img/s, ~9.3 s per epoch.

### Pilot campaign launched
- Depth sweep {6, 4, 8, 12} × conditions A–D, seed 0, recipe `configs/experiments/imagenette_depth_sweep/_recipe.yaml`
  (30 epochs, AdamW, lr 2.5e-4, wd 0.05, cosine, 3 warmup epochs, batch 128, bf16, drop_path 0.1, clip 1.0).
  Launcher log: `experiments/_campaigns/20261207-120048.log`. Results: see the next entry and RESULTS.md.

---

## 2026-12-07: Pilot depth sweep results (seed 0, preliminary)

- All 16 runs (depth {12, 8, 6, 4} × A–D) `completed`, rc = 0, with the same `source_sha256 b06c6fe05e66…`.
  Total ~2 h 14 min. Aggregate: `experiments/_aggregates/20261207-131450/`. Full tables: RESULTS.md §R2–R4.
- Test top-1 (A / B / C / D): d12 77.96 / 99.75 / 77.38 / 99.82. d8 77.15 / 98.09 / 77.40 / 97.94.
  d6 76.28 / 95.41 / 76.23 / 97.07. d4 74.80 / 92.31 / 74.93 / 93.20. Teacher 99.82.
- Observations (preliminary): teacher-weight init gives +17.5 to +21.8 pp. Logit KD from random init gives no
  gain beyond noise. KD on top of init gives +1.66 pp at d6 and +0.89 pp at d4, and nothing measurable at d8 or d12.
- Problem found: with the shared lr 2.5e-4, teacher-initialized students lose accuracy during warmup (d12 B val
  99.68 → 97.04 → 99.05). The best-on-val checkpoint for d12 B and D is epoch 1. This is the documented LR confound.
  **Decision:** the next campaign adds an LR sweep per initialization (selection on val only) before any
  multi-seed claim about B versus D.
- No code changed during the campaign. After it, the test suite was re-run (see below).
- Post-campaign test run: 73 / 74 passed. `test_all_shipped_configs_validate` failed on
  `configs/experiments/imagenette_depth_sweep/_recipe.yaml`, a partial base without `experiment`, which was
  written after the test. Fix (test only, no framework code changed): files whose names start with `_` are
  include-only partials, validated through the configs that include them. After the fix: 74 / 74 pass.
  Convention: name include-only YAML partials `_*.yaml`.

---

## 2026-12-07: Hardware portability and ONNX export

Request from the maintainer: (1) a framework independent of hardware, with Docker images for RTX and A100 GPUs,
(2) ONNX exports of the distilled networks, to share.

- **Docker profiles** (`docker/build.sh`): `cu130` (driver ≥ 580; Thor, Blackwell, new drivers) and `cu126`
  (driver ≥ 525; A100 and RTX on older drivers). They use the same torch 2.14.1 and identical other pins.
  x86_64 wheels for both exist (checked on download.pytorch.org). `docker/run.sh` detects the Jetson nvidia runtime,
  falls back to `--gpus all`, or runs on the CPU. Image tags are now `distilllab:<profile>`. The pilot ran on the
  old `distilllab:latest`, which has the same torch, timm and numpy, without the ONNX packages.
- **Checks** (no silent fallback): `check_device_support` refuses GPUs outside the build's architectures and bf16
  on GPUs without native bf16. `scripts/check_env.py` reports readiness and runs a numerical self-test. On Thor:
  cu130 is ready (bf16 relative error of a ViT 9.3e-3, fp32 1.4e-6). cu126 correctly reports Thor (sm_110) as
  unsupported. The full test suite passes in both images (92 tests; the cu126 run used the CPU).
- Lesson: PyTorch reports that sm_80 code does not run on Jetson Orin (sm_87), an exception to the usual
  "same major version" rule. It is encoded and tested.
- **Aggregation** now groups by `hardware` and `precision` too, so GPUs are never averaged together.
- **ONNX** (`distilllab/deployment/`, `scripts/export_onnx.py`): all 16 pilot students exported and verified,
  RESULTS.md §R5. Bundle `exports/onnx/imagenette_depth_sweep_seed0/` with README, `predict_onnx.py`, model.json files.
- Not verified: x86 images, RTX and A100 runs (no such hardware here), ORT-CUDA and TensorRT.
- Source changed after the pilot. The new runs will have a different `source_sha256`. Framework behaviour on
  Thor and bf16 is unchanged (only checks were added), but by rule 8 new comparisons must not mix old and new runs
  without stating it.
- Export v2 (`exports/onnx/distilled_vit_imagenette_seed0_v2/`): self-describing names
  (`vit-s-d6_teacherinit_kd-t4_imagenette10_s0.onnx`), with architecture, training method, classes, preprocessing,
  accuracy and source run stored in each file's `metadata_props`. `predict_onnx.py` needs no sidecar. The ONNX test
  accuracies are identical to the first export for all 16 models. The first bundle (`imagenette_depth_sweep_seed0/`)
  is superseded.

---

## 2026-12-07: Cleanup, campaign 2 started

- Cleanup (maintainer's request): removed the superseded ONNX bundle `exports/onnx/imagenette_depth_sweep_seed0/`
  (+ archive), the docker images `distilllab:latest` (pilot image, superseded by `distilllab:cu130` with the same
  pins plus onnx; the pilot's pip freeze stays in each run directory) and `distilllab:cu126` (cannot use Thor's
  GPU; rebuild on the target machine with `docker/build.sh cu126`), and `.pytest_cache`. Run directories in
  `experiments/` are kept: they are the evidence for RESULTS.md and the source of the ONNX exports.
- Campaign 2 approved by the maintainer ("kontynuuj z kampanią"), ~9–10 h on Thor. Pre-registered plan:
  EXPERIMENT_PROTOCOL.md §8.
- `scripts/generate_sweep.py` gained `--lr-random/--lr-teacher` (LR grids) and `--lr A=… B=…` (one LR per condition),
  `--prefix`, `--tag`, `--conditions`. Regenerating the pilot configs gives identical settings (only the free-text
  description differs).
- Stage 1 (LR selection) launched: 24 runs, `configs/experiments/imagenette_lr_sweep/`, seed 0, depths 6 and 4.
- Note: `source_sha256` covers `configs/` too, so stage 2 (whose configs are generated after stage 1) will have a
  different hash from stage 1 even if the framework code is unchanged. Each stage is internally consistent.
  Improvement for later: a separate hash of the framework code only.

---

## 2026-12-07: Campaign 2 stage 1 done, LRs chosen, stage 2 started

- Stage 1: 24/24 runs `completed` (log `experiments/_campaigns/20261207-172704.log`, 17:27–20:10, NVIDIA Thor, bf16).
- New analysis CLI `scripts/compare.py` (`distilllab/cli/compare.py`, tests `tests/test_compare.py`): `select-lr`
  implements the pre-registered rule of EXPERIMENT_PROTOCOL.md §8, `paired` the stage-2 paired differences.
  `aggregate.collect` rows now carry `lr` (from `config.resolved.yaml`). Suite: 100 passed.
- Selection (`experiments/_aggregates/campaign2_stage1_lr_selection/`, best-val top-1, mean of depths 6 and 4;
  measured, n = 1 per cell):

  | cond | LR grid → mean val | chosen | rule notes |
  |---|---|---|---|
  | A | 1.25e-4: 75.87, 2.5e-4: 75.45, 5e-4: 74.34 | **1.25e-4** | grid edge, margin 0.42 pp ≤ 0.5 → no extension |
  | B | 2.5e-5: 93.88, 7.5e-5: 94.93, 2.5e-4: 93.88 | **7.5e-5** | interior |
  | C | 1.25e-4: 75.82, 2.5e-4: 76.03, 5e-4: 75.50 | **2.5e-4** | interior |
  | D | 2.5e-5: 94.46, 7.5e-5: 95.35, 2.5e-4: 95.51 | **2.5e-4** | grid edge, margin 0.16 pp ≤ 0.5 → no extension |

  Test accuracy was not looked at for the choice (it is stored in the JSON as `per_depth_test_not_used`).
  Caveat: the A and D margins (0.42 and 0.16 pp) are within single-seed noise, so the choice is a protocol
  decision, not evidence that one LR is better. A lower LR for teacher-initialised CE (B) agrees with the
  pilot's "forgetting" observation (R2 obs. 4); for KD (D) the pilot LR was not worse.
- Determinism check (measured): stage-1 runs whose configuration equals a pilot run (LR 2.5e-4, seed 0) reproduce
  the pilot test top-1 exactly (d6 A 76.28, d6 B 95.41, d6 C 76.23, d6 D 97.07, d4 A 74.80, d4 B 92.31, d4 C 74.93,
  d4 D 93.20), despite the source hash change.
- Stage 2 configs: `configs/experiments/imagenette_depth_sweep_v2/` (generated with
  `--lr A=1.25e-4 B=7.5e-5 C=2.5e-4 D=2.5e-4`), launched with seeds 1, 2, 3 (48 runs).

---

## 2026-12-08: Campaign 2 stage 2 done

- 48/48 runs `completed` (20:12 → 02:54, log `experiments/_campaigns/20261207-201236.log`). Results and
  analysis: RESULTS.md §R6.
- Main change from the pilot: with tuned LRs, KD on top of teacher init (D − B) is positive only at depth 4
  (+0.71 pp). It is negative at 8 and 6, so the pilot's depth-6 advantage was mostly B's too-high LR. R2 obs. 3 is
  marked as revised by R6.
- Open question (would need new runs, maintainer approval): D at B's LR (7.5e-5), seeds 1–3, depths 8 and 6
  (6 runs, ~50 min, *estimate*), to separate "KD" from "LR" in D − B.
- Aggregate folder renamed `experiments/_aggregates/campaign2_stage2_aggregate/` (was a timestamp).
- `scripts/export_onnx.py` gained `--note` (text for the bundle README); the README template no longer hardcodes
  pilot model names and numbers (`{{EXAMPLE}}`, `{{NOTE}}`). Suite: 100 passed.
- New ONNX bundle `exports/onnx/distilled_vit_imagenette_campaign2/` (best-val seed per cell, RESULTS.md §R7).
  Pilot bundle `distilled_vit_imagenette_seed0_v2` deleted as superseded (reproducible from the R2 runs).
- Colleague report (Claude Doc) updated with the R6 numbers, the new chart and the new bundle.
- 2026-12-08: same-session benchmark of teacher and students plus teacher ONNX export (RESULTS.md §R8) for the colleague report; report gained a French tab and a note that the teacher is supervised DeiT-S, not DINOv2.
- Bundle renamed to `exports/onnx/compressed_vit_imagenette_campaign2/` (+ re-packed .tar.gz): the recommended d6/d8/d12 models are layer-pruned + fine-tuned (B), not distilled, so "distilled" in the name was misleading (maintainer's request).

---

## 2026-12-08: Campaign 3 (DeiT-Tiny width) started

- Maintainer's request: 192-channel students (8, 6, 4 blocks) for the target accelerator; also asked whether to
  test on full ImageNet (answer and proposal in the conversation; ImageNet needs licence acceptance and download
  by the maintainer, not started).
- New configs: `configs/models/teacher_deit_tiny.yaml`, `configs/experiments/imagenette_tiny_depth_sweep/`
  (12 files, generated). Dry run checked: teacher `deit_tiny_patch16_224`, student 192/3 heads, 10 classes,
  drop_path 0.1, blocks 0,2,4,7,9,11 transferred (100 % of the student's tensors).
- Pitfall found: a student-geometry base file listed after the recipe in `_base_` re-imposed `num_classes: 1000`
  and `drop_path_rate: 0.0`. The recipe sets the width in its own body instead.
- Pre-registration: EXPERIMENT_PROTOCOL.md §9. Launched with seeds 1, 2, 3 (36 runs).
- 2026-12-08: campaign 3 completed, 36/36 runs rc=0 (log experiments/_campaigns/20261208-120026.log). Paired
  analysis in experiments/_aggregates/campaign3_paired; same-session benchmark of Tiny and Small teachers and
  students in experiments/_reference/benchmark_20261208_tiny. Results in RESULTS.md §R9. Report (PL + FR tabs)
  gained a reference-models table and a students table with Thor latency and Imagenette / ImageNet-1k status.
- 2026-12-08: export made teacher-agnostic (README template `{{TEACHER}}`, license note via `teacher_label()`, the
  DeiT-Small-specific sentences removed; test added, suite 101 passed). Exported the Tiny bundle
  `exports/onnx/compressed_vit_tiny_imagenette_campaign3/` and the DeiT-Tiny teacher ONNX (RESULTS.md §R9).
  Report tables rebuilt in both tabs: separate B / D accuracy columns, teacher rows, difference to teacher,
  measured ONNX sizes, explanation that accuracy is % of the 3,925 test images (not relative to the teacher).
- 2026-12-08: ImageNet-1k, stage 1 (evaluation only) prepared; maintainer decision: validation split only on Thor,
  ImageNet training later on an A100. Added `scripts/prepare_imagenet.py` (Hub parquet -> `data/imagenet/val/<wnid>/`,
  pinned commit, shard sha256, label order checked against timm), evaluation-only ImageFolder datasets (no train
  split; training refuses them), `configs/experiments/imagenet1k_eval/{deit_small,deit_tiny}.yaml` (teacher, and
  students pruned without fine-tuning; depth 12 must equal the teacher), `HF_TOKEN` pass-through in docker/run.sh,
  pinned `pyarrow==26.0.1` and `huggingface_hub==2.6.0` in the image (rebuilt). Tests 104 passed.
  Blocked on data access: the gated `ILSVRC/imagenet-1k` needs the maintainer to accept its terms and provide a token.
- 2026-12-09: ImageNet-1k validation prepared (50,000 images, 50 per class, 6.4 GB; manifest data/imagenet/val.manifest.json)
  and evaluated: teachers and pruned-without-fine-tuning students, RESULTS.md §R10. The first evaluation batch was
  interrupted with the previous session after the Tiny part; the Small part was run afterwards in the same output dir.
- 2026-12-09: report (PL + FR) updated with the ImageNet-1k results (§R10). Shared-server limits: `CPUSET` in
  docker/run.sh (`--cpuset-cpus`), data loader capped to usable cores (`usable_cpus()`); GPU choice via
  `GPUS=device=<i>`. Bug found while measuring data loading: timm RandAugment `PosterizeIncreasing` asks Pillow
  13 to keep 0 bits, which now raises; ImageNet training with `imagenet1k.yaml` would have crashed. Fixed by a
  compatibility op that returns the black image old Pillow produced (Imagenette recipes do not use RandAugment,
  so earlier campaigns are unaffected). Measured loader throughput (Thor CPU, DeiT augmentation): 4 cores 641,
  8 cores 1,653, 14 cores 2,802 img/s. Campaign 4 (ImageNet-1k fine-tuning on an A100) proposed in
  EXPERIMENT_PROTOCOL.md §10, awaiting approval.
- 2026-12-09: maintainer decision: 12 CPU cores per A100 run (EXPERIMENT_PROTOCOL.md §10 updated; recipe itself
  still awaiting approval). Repository clean-up before the first push: removed unused imports (runner, benchmark,
  a test) and the unused `RunDir.read_json`, fixed a stale config path in `evaluate.py`'s help, rewrote README.md in
  plain language (what the project does, findings so far, multi-GPU usage), refreshed KNOWN_LIMITATIONS (LR
  confound, CPU data loading, Pillow workaround) and ROADMAP. No change to training behaviour.
- 2026-12-09: Campaign 4 configs added (`configs/experiments/imagenet1k_finetune/`: recipe at widths 384 and 192,
  stage-1 LR check d6 B/D × {5e-5, 1e-4, 2.5e-4}, 5 epochs), checked with `--dry-run` on Thor (no train split
  here, so not trained). Apache-2.0 LICENSE file added. Nothing launched; the A100 runs are started by the maintainer.
- 2026-12-09: maintainer's choice: campaign 4 starts with DeiT-Tiny width at depth 4 (teacher blocks 0, 4, 7, 11;
  2.16 M parameters with the 1000-class head; 0.54 % ImageNet top-1 before fine-tuning, R10). The stage-1 LR check
  now runs on Tiny d4 instead of d6 (`lr_check/d4_{B,D}_lr*.yaml`; the d6 files were removed, never run).
- 2026-12-09: first run on the A100 server (x86_64, image cu130 built there; 107 tests pass): stage-0 throughput
  check `imagenet1k_throughput_check/20261209-181824_s0_238db4` completed (200 steps; ImageNet from a local
  ILSVRC-2012 copy in torchvision layout, 1,268,347 / 12,820 / 50,000 images). Maintainer's decision: skip the LR
  check and run Tiny d4 B and D for 30 epochs at LR 1e-4 (`imagenet1k_finetune/tiny/`, EXPERIMENT_PROTOCOL §10).
- 2026-12-09: A100 throughput, measured (`imagenet1k_throughput_check/20261209-181824_s0_238db4`, Tiny d4 D, batch 256,
  bf16, 12 cores, 12 loader workers): 1,586 img/s over the 200 steps (32.3 s), ≈ 1,760 img/s after the first
  20 steps, oscillating 1,500–2,460 between log windows (typical of a data-loading limit; GPU utilisation not
  recorded). Derived: ≈ 12 min per epoch, ≈ 6 h per 30-epoch run. Run overhead (file scan, final evaluation,
  benchmark) ≈ 2.5 min. Lower per-core rate than Thor's CPU (≈ 147 vs 200 img/s per core); cause not identified
  (CPU or network storage).
- 2026-12-09: maintainer revised the decision: the stage-1 LR check (Tiny d4, B and D × {5e-5, 1e-4, 2.5e-4},
  5 epochs) runs first; the full Tiny d4 runs follow with the chosen LR.
- 2026-12-10: campaign 4 stage 1 finished on the A100 (6/6 completed, ≈ 58 min each; 3 runs interrupted by hand at
  start-up are kept, unused). Chosen LR 2.5e-4 by the pre-registered rule (RESULTS.md §R11; values read on the
  server, run directories not yet copied here). `imagenet1k_finetune/tiny/d4_{B,D}.yaml` regenerated with LR 2.5e-4.
- 2026-12-10: A100 run directories imported (archive without checkpoints, unpacked separately, no name collisions,
  copied with no-clobber): 9 stage-1 runs, the throughput check and 2 campaign logs. Metrics match the values in
  RESULTS.md §R11; R11 now cites the local copies and adds hardware, top-5, agreement and per-epoch curves.
- 2026-12-10: bug fixed in `scripts/aggregate.py`: runs were grouped without the learning rate, so the stage-1
  summary pooled the three LRs as if they were seeds (n = 3, ±3 pp). The LR is now part of the group key and a
  table column (test `test_aggregate_never_pools_learning_rates`). Earlier campaigns used one LR per condition, so
  their aggregates are unaffected (checked on campaign 2). `_aggregates/campaign4_stage1/` regenerated (it was
  minutes old and wrong). RESULTS numbers were always per run and did not change.
- 2026-12-11: campaign 4 Tiny d4 B and D finished on the A100 (5 h 37 min and 5 h 40 min) and were imported
  (archive with best checkpoints, unpacked separately, no collisions). RESULTS.md §R12: B 56.60 %, D 54.32 % test
  top-1 (teacher 72.20 % on the A100, 72.19 % on Thor). The server's tree was "dirty" only through an untracked
  archive; the code equals commit 6c501d2. ONNX export made dataset-aware: `--dataset-root` (runs trained with
  `dataset.root=/data` keep that path in their config), README and license text per dataset (Imagenette or
  ImageNet-1k), and a bundle now refuses to mix datasets (2 new tests, 110 pass).
- 2026-12-11: maintainer asked whether a larger teacher could help the Tiny d4 student. Added
  `student.initialization.source` (copy weights from one model, distil from another; validated, recorded in
  `init_report.json`, test `test_initialization_source_separates_init_from_the_kd_teacher`). Measured candidate
  teachers on Thor (RESULTS.md §R13): DeiT-Base 81.96 %, DeiT-III Large 84.77 %. Configs
  `imagenet1k_finetune/tiny_big_teacher/d4_D_{deit_base,deit3_large}.yaml` (dry-run only); proposal in
  EXPERIMENT_PROTOCOL.md §10, not approved.
- 2026-12-14: imported the larger-teacher runs from the A100 (archive with best checkpoints, unpacked separately, no
  collisions): Tiny d4 distilled from DeiT-Base, 52.61 % test top-1 (RESULTS.md §R14), plus the two throughput checks
  (DeiT-Base ≈ 1,700 img/s, data-bound; DeiT-III Large 867 img/s, GPU-bound). The DeiT-III Large training run is not
  in the archive and not in any campaign log: it was not started (to confirm with the maintainer). Config identical to
  R12's D apart from the teacher (checked on the resolved configs and init reports).
- 2026-12-14: `scripts/aggregate.py` pooled runs with different KD teachers (D and D-Base shown as n = 2). The teacher
  and the initialization source are now part of the group key and shown in the table (test
  `test_aggregate_never_pools_different_teachers`; older campaigns unchanged, checked on campaign 2).
  `_aggregates/campaign4_tiny_d4_teachers/` regenerated (minutes old). RESULTS numbers are per run and unaffected.

