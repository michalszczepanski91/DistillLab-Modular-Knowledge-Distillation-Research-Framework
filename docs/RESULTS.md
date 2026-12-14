# Results

Only numbers that come from run directories under `experiments/` appear here. Each one cites its source.
Labels: **measured** (read from a run), **derived** (computed from measured values), **preliminary**
(single seed, not a final claim), **hypothesis** (see RESEARCH_QUESTIONS.md).

---

## R1. Teacher reference on Imagenette (measured)

DeiT-S `deit_small_patch16_224.fb_in1k`, logits restricted to the 10 Imagenette classes, no fine-tuning.

| split | images | top-1 (fp32) | top-1 (bf16) |
|---|---|---|---|
| val (hold-out of the official train split) | 947 | 99.79 | 99.79 |
| test (official val split) | 3,925 | 99.82 | 99.82 |

Source: `experiments/_reference/teacher_deit_small_imagenette10_{fp32,bf16}.json`. Caveat: possible overlap of
ImageNet-1k train and Imagenette (assumption, unverified; EXPERIMENT_PROTOCOL.md §4).

## R2. Pilot depth sweep, Imagenette, conditions A–D (preliminary: seed 0, n = 1)

**Recipe** (identical for all 16 runs): `configs/experiments/imagenette_depth_sweep/_recipe.yaml`. 30 epochs,
AdamW lr 2.5e-4, wd 0.05, cosine schedule with 3 warmup epochs, batch 128, bf16, drop_path 0.1, grad clip 1.0,
RandomResizedCrop(scale 0.35–1) and flip. KD = 0.5 CE + 0.5 T²·KL with T = 4. Teacher init uses
`uniform_teacher_blocks` (linspace) plus embeddings, final norm and the class-subset head.
All runs share `source_sha256 b06c6fe05e66…` (provenance.json). Campaign log:
`experiments/_campaigns/20261207-120048.log`. Aggregate: `experiments/_aggregates/20261207-131450/`
(`summary.md`, `runs.csv`, `test_top1_vs_depth.png`).

**Reported checkpoint:** best `val` top-1 evaluated on `test` (`final_metrics.json → evaluation.best.test`).

### Test top-1 (%) (measured)

| depth | params (M) | GMACs | A random + CE | B teacher-init + CE | C random + KD | D teacher-init + KD |
|---|---|---|---|---|---|---|
| 12 | 21.67 | 4.599 | 77.96 | 99.75 | 77.38 | **99.82** |
| 8 | 14.57 | 3.085 | 77.15 | **98.09** | 77.40 | 97.94 |
| 6 | 11.02 | 2.328 | 76.28 | 95.41 | 76.23 | **97.07** |
| 4 | 7.47 | 1.571 | 74.80 | 92.31 | 74.93 | **93.20** |

Teacher: 99.82. The student's parameter count includes the 10-class head (the teacher has 22.05 M with its
1000-class head).

### Best epoch (by val), last-epoch test top-1, teacher agreement on test (measured)

| run | best epoch | test top-1 (best) | test top-1 (last) | agreement (best) | run dir |
|---|---|---|---|---|---|
| d12 A | 29 | 77.96 | 77.99 | 77.91 | `imagenette_d12_A_random_supervised/20261207-122917_s0_bcb22e` |
| d12 B | 1 | 99.75 | 98.47 | 99.77 | `imagenette_d12_B_teacherinit_supervised/20261207-123930_s0_19cf39` |
| d12 C | 29 | 77.38 | 77.66 | 77.35 | `imagenette_d12_C_random_logit_kd/20261207-124945_s0_c7cbf2` |
| d12 D | 1 | 99.82 | 99.39 | 99.87 | `imagenette_d12_D_teacherinit_logit_kd/20261207-130209_s0_0463f0` |
| d8 A | 30 | 77.15 | 77.15 | 77.10 | `imagenette_d8_A_random_supervised/20261207-115430_s0_86b7f4` |
| d8 B | 28 | 98.09 | 97.99 | 98.14 | `imagenette_d8_B_teacherinit_supervised/20261207-120208_s0_3be803` |
| d8 C | 28 | 77.40 | 77.17 | 77.38 | `imagenette_d8_C_random_logit_kd/20261207-120946_s0_6fa8fa` |
| d8 D | 24 | 97.94 | 98.01 | 98.04 | `imagenette_d8_D_teacherinit_logit_kd/20261207-121931_s0_fab908` |
| d6 A | 27 | 76.28 | 76.36 | 76.25 | `imagenette_d6_A_random_supervised/20261207-110052_s0_59a4c7` |
| d6 B | 17 | 95.41 | 96.54 | 95.41 | `imagenette_d6_B_teacherinit_supervised/20261207-110709_s0_f77cf0` |
| d6 C | 26 | 76.23 | 76.48 | 76.18 | `imagenette_d6_C_random_logit_kd/20261207-111330_s0_3d1a1e` |
| d6 D | 24 | 97.07 | 97.25 | 97.15 | `imagenette_d6_D_teacherinit_logit_kd/20261207-112154_s0_fb3124` |
| d4 A | 26 | 74.80 | 75.26 | 74.78 | `imagenette_d4_A_random_supervised/20261207-113018_s0_66b71f` |
| d4 B | 24 | 92.31 | 92.92 | 92.33 | `imagenette_d4_B_teacherinit_supervised/20261207-113516_s0_40a7b1` |
| d4 C | 27 | 74.93 | 74.88 | 74.90 | `imagenette_d4_C_random_logit_kd/20261207-114017_s0_ddf6a0` |
| d4 D | 28 | 93.20 | 93.20 | 93.27 | `imagenette_d4_D_teacherinit_logit_kd/20261207-114724_s0_1a41f7` |

All directories are under `experiments/`. All 16 runs have status `completed`. None failed or was interrupted.

### Derived differences (percentage points, test top-1, best checkpoint)

| depth | B − A (weights) | C − A (logit KD) | D − B (KD on top of init) | (D − B) − (C − A) (interaction) |
|---|---|---|---|---|
| 12 | +21.78 | −0.59 | +0.08 | +0.66 |
| 8 | +20.94 | +0.25 | −0.15 | −0.41 |
| 6 | +19.13 | −0.05 | +1.66 | +1.71 |
| 4 | +17.50 | +0.13 | +0.89 | +0.76 |

**Scale of noise (derived, partial).** The binomial standard error of a test accuracy on 3,925 images is about
0.66–0.69 pp at ~76 %, 0.27–0.43 pp at 92–97 %, and < 0.1 pp at > 99.7 %. This counts only test-sampling noise.
Seed-to-seed training variance is **not measured yet** and is usually larger. Every difference below ~1 pp
(all C − A values, D − B at depths 12 and 8) is therefore indistinguishable from noise in this pilot.

### Preliminary observations (single seed; not final claims)

1. **Teacher-weight initialization dominates.** B − A is +17.5 to +21.8 pp at every depth. Students trained from
   random initialization on ~8.5k images plateau at 75–78 % regardless of depth. This agrees with H1a.
2. **Logit KD from a random initialization did not help here** (C − A between −0.6 and +0.3 pp, inside the noise).
   Possible reasons (hypotheses, untested): the data-limited regime caps both A and C; 30 epochs are too few for KD
   to pay off from scratch (KD is known to need long schedules); the fixed loss weights and temperature are not tuned.
3. **[Revised by R6: with tuned LRs, only depth 4 benefits.]** **KD on top of teacher initialization helped most at the shallow depths**: +1.66 pp at depth 6 and +0.89 pp at
   depth 4. At depths 8 and 12 the change is within noise. This is consistent with H1b in direction but is not
   monotonic (depth 6 > depth 4), and n = 1.
4. **Fine-tuning damages an already converged student.** At depth 12, B and D start at the teacher's accuracy. Val
   top-1 falls during warmup to the peak LR (d12 B: 99.68 at epoch 1, 97.04 at epoch 11, 99.05 at epoch 30; see
   `metrics/epochs.csv`). Checkpoint selection on val therefore picks epoch 1. The last checkpoint is
   1.28 pp (B) and 0.43 pp (D) below it on test. KD softened the drop. The shared LR of 2.5e-4 is the likely
   cause (the LR confound in EXPERIMENT_PROTOCOL.md §1), which supports H1c's "forgetting" reading. The d8 B curve
   shows the same dip (97.99 → 95.46 → 97.89).
5. **Accuracy and agreement move together.** In every run, teacher agreement is within 0.1 pp of test top-1
   because the teacher is almost always right (99.82 %). On this dataset RQ3 (fidelity versus accuracy) cannot be
   separated. A harder dataset is needed.

## R3. Inference cost of the students (measured, Thor, bf16, eager PyTorch)

From `final_metrics.json → benchmark` of the condition A run at each depth. 20 warmup and 100 timed iterations,
median latency.

| depth | params (M) | GMACs | latency bs1 (ms) | throughput bs1 (img/s) | latency bs64 (ms) | throughput bs64 (img/s) |
|---|---|---|---|---|---|---|
| 12 | 21.67 | 4.599 | 2.89 | 343 | 26.35 | 2,429 |
| 8 | 14.57 | 3.085 | 2.02 | 488 | 18.80 | 3,403 |
| 6 | 11.02 | 2.328 | 1.57 | 635 | 15.04 | 4,256 |
| 4 | 7.47 | 1.571 | 1.20 | 828 | 11.26 | 5,677 |

Derived: depth 6 + D has 2.75 pp lower test accuracy than the teacher, 1.84× the teacher's batch-1 speed, and 1.75× its
batch-64 throughput (the teacher has Student-12's architecture and the same cost). Eager PyTorch at batch 1 is launch-bound, so these speed-ups are not TensorRT numbers (M6).

## R4. Training cost (measured)

Wall time per 30-epoch run, including the final evaluation and benchmark, from the campaign log:
depth 12: 10.2 min (CE) and 12.4 min (KD). Depth 8: 7.6 and 9.8. Depth 6: 6.3 and 8.4. Depth 4: 5.0 and 7.1.
The teacher forward pass adds ~2.1–2.2 min per run. Whole sweep: ~2 h 14 min on one Thor.

## R5. ONNX exports of the 16 pilot students (measured)

Bundle: `exports/onnx/distilled_vit_imagenette_seed0_v2/` (+ `.tar.gz`, 776 MB; self-describing file names and
metadata inside each .onnx), produced by
`scripts/export_onnx.py --root experiments --filter imagenette_d --eval-test --archive` from the best checkpoints
of the R2 runs. Format: fp32, opset 18, dynamic batch, input `pixel_values`, output `logits`.

- PyTorch (fp32, CPU) and onnxruntime (CPU) agree on 8 real test images at batch sizes 1 and 8. The max abs logit
  difference is 2.4e-6 to 1.5e-5, and the argmax is identical for all 16 models.
- Test top-1 with onnxruntime on all 3,925 test images is within **3 images** (≤ 0.08 pp) of the R2 numbers
  for every model. 7 of 16 are identical. The R2 numbers were measured in bf16 on the GPU, the ONNX numbers in fp32 on the CPU.
  Per-model values: `<bundle>/README.md` and `<name>.json → metrics_onnx_measured`.
- The bundle's standalone `predict_onnx.py` (numpy + Pillow + onnxruntime) reproduces the training eval transform
  (max difference < 1e-5, `tests/test_deployment.py`). It classified one test image per class correctly with
  `d6_D` (manual check, 2026-12-07).
- Sizes: 83 MB (depth 12), 56 MB (8), 42 MB (6), 28 MB (4).

## R6. Campaign 2: depth sweep with tuned learning rates, 3 seeds (measured; derived differences)

**Design** (pre-registered, EXPERIMENT_PROTOCOL.md §8): the R2 recipe, except that each condition uses the LR chosen
in stage 1 on validation data (RESEARCH_LOG 2026-12-07): A 1.25e-4, B 7.5e-5, C 2.5e-4, D 2.5e-4. Seeds 1, 2, 3
(seed 0 was used for the LR choice and is excluded). 48/48 runs `completed`, NVIDIA Thor, bf16. Configs:
`configs/experiments/imagenette_depth_sweep_v2/`. Campaign log: `experiments/_campaigns/20261207-201236.log`.
Analysis: `experiments/_aggregates/campaign2_stage2_paired/` (`scripts/compare.py paired`, per-run list in
`paired.json`) and `experiments/_aggregates/campaign2_stage2_aggregate/` (`summary.md`, `runs.csv`, figure).
Reported checkpoint: best val, evaluated on test (3,925 images).

### Test top-1 (%), mean ± std over 3 seeds (measured)

| depth | A random + CE | B teacher-init + CE | C random + KD | D teacher-init + KD |
|---|---|---|---|---|
| 12 | 76.83 ± 0.24 | **99.87 ± 0.04** | 76.80 ± 0.12 | 99.73 ± 0.14 |
| 8 | 76.62 ± 0.45 | **98.78 ± 0.13** | 76.03 ± 0.72 | 98.37 ± 0.04 |
| 6 | 75.19 ± 0.13 | **97.15 ± 0.15** | 75.53 ± 0.59 | 96.56 ± 0.10 |
| 4 | 74.83 ± 0.45 | 92.65 ± 0.15 | 75.04 ± 0.48 | **93.36 ± 0.13** |

Teacher: 99.82. Teacher agreement is within 0.1 pp of test top-1 in every cell (see `summary.md`).
Best epochs: d12 B and D are 1–2 for all seeds (the copied teacher is not improved by fine-tuning). Elsewhere they are 11–30,
except one run (d8 D seed 3, epoch 1).

### Paired differences (pp, same seed, test top-1; derived)

t = mean / SE with n = 3. Two-sided 95 % needs |t| > 4.30 (t distribution, 2 df). The pre-registered criterion
|mean| > 2 SE is more lenient. Both are given.

| depth | B − A (teacher weights) | C − A (KD from scratch) | D − B (KD on top of weights) | D − A (both) |
|---|---|---|---|---|
| 12 | +23.04 (t 155) | −0.03 (t −0.5) | −0.14 (t −1.5) | +22.90 |
| 8 | +22.16 (t 70) | −0.59 (t −3.7)¹ | **−0.41 (t −6.0)** | +21.75 |
| 6 | +21.95 (t 136) | +0.34 (t 0.8) | **−0.59 (t −5.3)** | +21.37 |
| 4 | +17.82 (t 53) | +0.21 (t 1.0) | **+0.71 (t 5.7)** | +18.53 |

¹ passes the 2 SE criterion but not the t test. 16 comparisons were made, so expect about one false "yes" at the
lenient level.

### Findings (n = 3; this dataset, recipe and hardware only)

1. **Teacher-weight initialization is the dominant factor** (+17.8 to +23.0 pp at every depth, all seeds). This
   confirms R2 obs. 1.
2. **Logit KD from random initialization gives no gain** at any depth (−0.6 to +0.3 pp). This confirms R2 obs. 2.
3. **Logit KD on top of teacher initialization helps only at depth 4** (+0.71 pp). At depths 8 and 6 it is
   slightly **worse** (−0.41, −0.59 pp), and at depth 12 there is no difference. **This revises R2 obs. 3.** The
   pilot's +1.66 pp at depth 6 came mostly from B's too-high pilot LR: B d6 rose from 95.41 (pilot, LR 2.5e-4, seed 0)
   to 97.15 ± 0.15 with LR 7.5e-5. D did not change (97.07 → 96.56 ± 0.10).
4. **Confound to keep in mind:** B and D run at different LRs (each at its own validation-selected LR), so D − B
   compares "method + its LR". In stage 1 D's choice between 2.5e-4 and 7.5e-5 was decided by 0.16 pp of
   validation (single seed). D at 7.5e-5 with seeds 1–3 was not run, so "KD hurts at depths 6–8" may be an LR artefact
   (hypothesis, untested).
5. **Best model per depth** (for deployment): d12 B 99.87, d8 B 98.78, d6 B 97.15, d4 D 93.36.
6. Seed-to-seed std is 0.04–0.15 pp for teacher-initialized students and 0.12–0.72 pp for random ones.
   Single-seed differences below ~1 pp (R2) were indeed not interpretable.

## R7. ONNX exports of the campaign-2 students (measured)

Bundle: `exports/onnx/compressed_vit_imagenette_campaign2/` (+ `.tar.gz`, 776 MB). For each depth × method, the
seed with the best **validation** top-1 among seeds 1–3 (test not used for the choice). Run list: the bundle's
`manifest.json`. Same format as R5 (fp32, opset 18, dynamic batch, self-describing metadata).

- PyTorch fp32 CPU vs onnxruntime CPU on 8 test images, batch 1 and 8: max abs logit diff 2.7e-6 to 1.5e-5,
  argmax identical for all 16.
- Full test set through onnxruntime: within **5 images** (≤ 0.13 pp) of the training-time bf16 GPU measurement for
  every model, 6 of 16 identical.
- Recommended files (best mean method per depth, R6): `vit-s-d12_teacherinit_ce_imagenette10_s3` (99.82),
  `vit-s-d8_teacherinit_ce_imagenette10_s2` (98.60), `vit-s-d6_teacherinit_ce_imagenette10_s2` (97.25),
  `vit-s-d4_teacherinit_kd-t4_imagenette10_s2` (93.45); ONNX test top-1 in brackets.

The R5 bundle (`distilled_vit_imagenette_seed0_v2`, pilot seed-0 models) was deleted on 2026-12-08 as superseded;
it can be regenerated from the R2 run directories with the command in R5.

## R8. Teacher vs students: cost and accuracy side by side (measured, Thor, 2026-12-08)

All latency numbers from one session: `scripts/benchmark.py` (eager PyTorch, bf16, 20 warmup + 100 iterations,
median), files in `experiments/_reference/benchmark_20261208/`. Weights do not affect speed. FLOPs = 2 × MACs
(FlopCounterMode, matmul/conv/attention). ONNX sizes in MB = 10⁶ bytes (fp32, opset 18): students from
`exports/onnx/compressed_vit_imagenette_campaign2/`, teacher exported with the same `export_onnx` to
`exports/onnx/teacher_deit_small/` (1000-class head; PyTorch vs ORT max abs diff 1.7e-5, argmax equal).
Accuracy: Imagenette test top-1, best method per depth (R6, mean ± std over 3 seeds); teacher logits restricted to
the 10 classes (R1).

| model | blocks | params (M) | GFLOPs | latency bs1 (ms) | speed-up | throughput bs64 (img/s) | ONNX (MB) | test top-1 (%) |
|---|---|---|---|---|---|---|---|---|
| teacher DeiT-S (supervised, IN-1k) | 12 | 22.05 | 9.20 | 2.82 | 1.00× | 2,417 | 89.0 | 99.82 |
| student d12, B | 12 | 21.67 | 9.20 | 2.85 | 0.99× | 2,432 | 87.5 | 99.87 ± 0.04 |
| student d8, B | 8 | 14.57 | 6.17 | 1.97 | 1.43× | 3,390 | 58.9 | 98.78 ± 0.13 |
| student d6, B | 6 | 11.02 | 4.66 | 1.58 | 1.79× | 4,205 | 44.5 | 97.15 ± 0.15 |
| student d4, D | 4 | 7.47 | 3.14 | 1.12 | 2.52× | 5,711 | 30.2 | 93.36 ± 0.13 |

Derived: speed-up = teacher bs1 latency / student bs1 latency. The R3 numbers (pilot, measured inside training runs)
differ by ≤ 0.08 ms. R3/R5 ONNX sizes were MiB (83/56/42/28 MiB = 87.5/58.9/44.5/30.2 MB). The students were not
evaluated on full ImageNet-1k (they have 10-class heads).

## R9. Campaign 3: DeiT-Tiny width (192 ch), depths 8/6/4 (measured; derived differences)

Source: `experiments/_aggregates/campaign3_paired/` (36 completed runs, Thor, bf16, 2026-12-08), benchmark
`experiments/_reference/benchmark_20261208_tiny/` (same session for every row; d12 Small student from R8).
Teacher DeiT-Tiny (`deit_tiny_patch16_224.fb_in1k`), Imagenette restricted to 10 classes: test 98.80 %.
LRs reused from campaign 2 (assumption, §9).

| width | depth | params (M) | GFLOPs | bs1 latency (ms) | bs64 (img/s) | B test top-1 | D test top-1 |
|---|---|---|---|---|---|---|---|
| teacher Tiny | 12 | 5.72 | 2.51 | 2.95 | 4,244 | 98.80 (teacher) | |
| teacher Small | 12 | 22.05 | 9.20 | 2.83 | 2,446 | 99.82 (teacher) | |
| 384 | 8 | 14.57 | 6.17 | 1.92 | 3,361 | 98.78±0.13 | 98.37 |
| 384 | 6 | 11.02 | 4.66 | 1.56 | 4,182 | 97.15±0.15 | 96.56 |
| 384 | 4 | 7.47 | 3.14 | 1.11 | 5,505 | 92.65 | 93.36±0.13 |
| 192 | 8 | 3.75 | 1.69 | 1.92 | 5,681 | 97.51±0.21 | 97.75±0.06 |
| 192 | 6 | 2.86 | 1.28 | 1.56 | 6,881 | 95.25±0.11 | 95.80±0.19 |
| 192 | 4 | 1.97 | 0.87 | 1.09 | 8,958 | 89.83±0.33 | 91.59±0.40 |

Tiny A/C (scratch): 69.1–72.6 %. Paired differences (n=3; t = mean/(std/√3), |t| > 4.30 for 2 df):
B−A +20.7 to +26.1 (all supported); C−A +1.15 (d8, not), +2.00 (d6, t≈4.9), +2.13 (d4, t≈4.9);
D−B +0.24 (d8, not), +0.55 (d6, passes 2×SE, t≈3.2 fails), +1.76 (d4, t≈5.1, supported).

Findings:
1. Quality per FLOP favours width reduction over depth reduction on Imagenette: Tiny d8 ≥ Small d6 at 2.8× fewer
   FLOPs; Tiny d6 > Small d4 by 2.4 pp at 2.5× fewer FLOPs (measured).
2. bs1 latency in eager PyTorch on Thor depends on depth, not width (Tiny = Small at equal depth, within 2 %);
   width shows only at bs64 (Tiny 1.6–1.7× throughput). Hypothesis: bs1 is kernel-launch bound; compiled
   (TensorRT) or target-accelerator latency is untested.
3. Logit KD on top of teacher weights helps more for the narrower student (d4 +1.76 pp), with the D−B LR
   confound of R6 still present.
4. Imagenette saturates (teachers 98.8–99.8 %); ImageNet-1k evaluation is proposed, pending data access.

ONNX (measured, 2026-12-08): bundle `exports/onnx/compressed_vit_tiny_imagenette_campaign3/` (+ .tar.gz), 12
students, best-val seed per cell; fp32 sizes d8 15.6 MB, d6 11.9 MB, d4 8.2 MB; PyTorch vs ORT max abs logit diff
≤ 1.5e-5, ONNX test top-1 within 3 images of PyTorch for every file. Teacher `exports/onnx/teacher_deit_tiny/`
(23.7 MB, 1000-class head, max abs diff 1.2e-5 on random inputs, argmax equal).

## R10. ImageNet-1k validation: teachers and students pruned WITHOUT fine-tuning (measured, Thor, 2026-12-08/09)

Source: `experiments/_reference/imagenet1k_eval_20261208/` (50,000 official val images prepared by
`scripts/prepare_imagenet.py` from `ILSVRC/imagenet-1k`@49e2ee26f381; bf16 unless noted). Configs
`configs/experiments/imagenet1k_eval/`. Pruned students copy teacher blocks (uniform_teacher_blocks), embeddings,
norm and 1000-class head, with no training at all.

| model | top-1 | top-5 | agreement with teacher |
|---|---|---|---|
| DeiT-Tiny teacher (bf16 / fp32) | 72.19 / 72.16 | 91.10 / 91.11 | |
| Tiny pruned d12 (= full copy) | 72.19 | 91.10 | 100.0 |
| Tiny pruned d8 | 47.31 | 72.90 | 53.22 |
| Tiny pruned d6 | 13.94 | 31.70 | 15.15 |
| Tiny pruned d4 | 0.54 | 2.06 | 0.59 |
| DeiT-Small teacher (bf16 / fp32) | 79.88 / 79.86 | 95.05 / 95.06 | |
| Small pruned d12 (= full copy) | 79.88 | 95.05 | 100.0 |
| Small pruned d8 | 64.38 | 85.90 | 70.53 |
| Small pruned d6 | 28.01 | 52.18 | 29.68 |
| Small pruned d4 | 2.53 | 8.68 | 2.63 |

Findings: the teachers reproduce the DeiT paper (72.2 / 79.8 %), and the d12 copies equal them exactly, which
validates data, label order and the transfer. Removing blocks without any training collapses accuracy quickly
(d6: 14 % Tiny, 28 % Small; d4: near chance), so the Imagenette B/D quality comes from the fine-tuning, and
ImageNet-1k numbers for pruned students require fine-tuning on ImageNet (planned on an A100). The narrower Tiny
loses more from pruning alone than Small at every depth.

## R11. ImageNet-1k fine-tuning, stage 1: learning-rate check, DeiT-Tiny width, depth 4 (measured, A100, 2026-12-09/10; preliminary)

Recipe `configs/experiments/imagenet1k_finetune/lr_check/` (EXPERIMENT_PROTOCOL.md §10): students with 4 DeiT-Tiny
blocks (0, 4, 7, 11) plus embeddings, norm and 1000-class head (2.16 M parameters), **5 epochs**, batch 256, bf16,
AdamW wd 0.05, cosine with 2 warm-up epochs, DeiT augmentation, seed 0, one NVIDIA A100-PCIE-40GB (driver
580.196.07, image cu130) and 12 CPU cores per run (≈ 11 min per epoch, ≈ 58 min per run). All six runs share
`source_sha256 7b69cfb9ce…` and the clean commit `1a3a567`. Data: ILSVRC-2012 train minus a 1 % hold-out (1,268,347 images), hold-out 12,820 (`val`),
official validation 50,000 (`test`). Starting point (R10): 0.54 % test top-1 before any training; teacher 72.19 %.

Top-1 (%), best epoch by `val`:

| LR | B (labels) val | B test | D (labels + teacher) val | D test | mean val (B, D) |
|---|---|---|---|---|---|
| 5e-5 | 45.46 | 41.67 | 44.66 | 41.08 | 45.06 |
| 1e-4 | 49.51 | 45.58 | 48.06 | 44.38 | 48.79 |
| **2.5e-4** | **51.79** | **48.68** | **50.64** | **47.08** | **51.22** |

Test top-5 / teacher agreement on test: B 67.53 / 47.17, 71.29 / 51.75, 73.83 / 55.37 and D 67.39 / 46.51,
70.83 / 50.65, 73.13 / 53.94 (LR 5e-5, 1e-4, 2.5e-4). Validation top-1 per epoch (epochs 1–5):

| run | ep 1 | ep 2 | ep 3 | ep 4 | ep 5 |
|---|---|---|---|---|---|
| B 5e-5 | 26.83 | 36.57 | 41.87 | 44.95 | 45.46 |
| B 1e-4 | 31.32 | 40.17 | 45.09 | 48.50 | 49.51 |
| B 2.5e-4 | 35.15 | 40.50 | 45.19 | 50.42 | 51.79 |
| D 5e-5 | 26.86 | 36.17 | 40.90 | 44.07 | 44.66 |
| D 1e-4 | 31.44 | 39.38 | 43.90 | 47.01 | 48.06 |
| D 2.5e-4 | 35.30 | 40.11 | 44.10 | 48.56 | 50.64 |

The best epoch is the last one in every run: accuracy was still rising when the 5-epoch schedule ended.

Source: run directories copied from the A100 server (archive of 2026-12-10, without checkpoints; values checked
against the copies; table `experiments/_aggregates/campaign4_stage1/`): `experiments/imagenet1k_lrcheck_tiny_d4_{B_teacherinit_supervised,D_teacherinit_logit_kd}_lr{5e-05,0.0001,0.00025}/`
runs `20261209-183923_s0_286402` (B 1e-4), `20261209-193755_s0_c3ce56` (B 2.5e-4), `20261209-203559_s0_eaf465` (B 5e-5),
`20261209-213249_s0_4cf3a5` (D 1e-4), `20261209-223001_s0_baf972` (D 2.5e-4), `20261209-232731_s0_de3500` (D 5e-5).
Three runs interrupted by hand at start-up (`…183317…`, `…183344…`, `…183525…`) are kept and not used.

Findings (single seed, 5 epochs; preliminary):
1. **Chosen LR: 2.5e-4** by the pre-registered rule (best mean hold-out top-1 over B and D, +2.4 pp over 1e-4).
   It is the largest LR of the grid, so a larger one was not tested. It equals the DeiT rule 5e-4 × batch/512 for
   batch 256.
2. Five epochs take the 4-block student from 0.54 % to 48.7 % test top-1 (B, 2.5e-4); the teacher has 72.2 %.
3. After 5 epochs B is ahead of D at every LR (val +0.8 to +1.5 pp). Whether KD catches up over 30 epochs is
   what the full runs will show.
4. Hold-out (`val`) accuracy is 3–4 pp above `test` in every run: the hold-out comes from the training
   distribution, so only `test` is comparable with published numbers.

## R12. ImageNet-1k fine-tuning, stage 2: DeiT-Tiny width, depth 4, B and D, 30 epochs (measured, A100, 2026-12-10/11; n = 1)

Configs `configs/experiments/imagenet1k_finetune/tiny/d4_{B,D}.yaml`: the R11 recipe with 30 epochs and the LR chosen in
R11 (2.5e-4, the same for B and D), seed 0. One NVIDIA A100-PCIE-40GB, 12 CPU cores, ≈ 11 min per epoch, 5 h 37 min (B)
and 5 h 40 min (D). Both runs: commit `6c501d2` (training code identical to R11's `1a3a567`; the only difference is
`aggregate.py`), `source_sha256 931a315977…`; the working tree held one untracked archive and no code change
(empty `git_diff.patch`). Runs `imagenet1k_tiny_d4_B_teacherinit_supervised/20261210-134457_s0_1bdd37` and
`imagenet1k_tiny_d4_D_teacherinit_logit_kd/20261210-192151_s0_ed9606`, copied from the server (best checkpoints
included, last checkpoints left there); table `experiments/_aggregates/campaign4_tiny_d4/`.

| model | best epoch | test top-1 | test top-5 | agreement with teacher (test) | hold-out top-1 |
|---|---|---|---|---|---|
| DeiT-Tiny teacher (12 blocks, 5.72 M) | | 72.20 | | | 78.52¹ |
| pruned to 4 blocks, no fine-tuning (R10) | | 0.54 | 2.06 | 0.59 | |
| **B**: 4 blocks, labels only (2.16 M) | 29 | **56.60** | **79.97** | 64.38 | 59.95 |
| **D**: 4 blocks, labels + teacher (KD, T = 4) | 30 | 54.32 | 78.97 | 62.75 | 57.84 |

¹ The hold-out is part of ImageNet-1k train, which the teacher was trained on, so this number is inflated; only
`test` (official validation, 50,000 images) compares students and teacher. The teacher's 72.20 % on the A100 (bf16)
matches 72.19 % on Thor (R10).

Derived: B − D = **+2.28 pp** test (+2.11 pp hold-out); B is 15.6 pp below the teacher, D 17.9 pp, with 38 % of the
teacher's parameters (2.16 M vs 5.72 M). From 5 to 30 epochs (R11, same LR): B +7.92 pp,
D +7.24 pp. Hold-out top-1 per epoch: B leads D from epoch 3 on (B 59.9, D 57.8 at the end), and both curves flatten
over the last 3–4 epochs. Inference on the A100 (bf16, eager PyTorch, measured in the same runs): 1.84 ms per image
at batch 1, ≈ 32,500 img/s at batch 64.

Findings (one seed per model; preliminary):
1. **On ImageNet-1k, logit KD did not help the 4-block Tiny student**: B (labels only) beats D by 2.28 pp. The sign
   agrees with every R11 comparison (B ahead at all 3 LRs after 5 epochs). Seed-to-seed variation on ImageNet is
   not measured yet; on Imagenette it was 0.1–0.4 pp for these students.
2. **This reverses the Imagenette result** for the same student (R9: D − B = +1.76 pp, n = 3). On Imagenette B and D
   ran at different LRs (7.5e-5 and 2.5e-4); here they share one. Hypothesis, untested: part of the Imagenette gain of
   D was the LR difference (the confound noted in R6/R9). Other differences: 1000 classes instead of 10, 150× more
   training images, a teacher that is right only 72 % of the time on test.
3. Fine-tuning recovers most of what pruning destroyed: 0.54 % → 56.6 %, but the 4-block student stays far below
   the 12-block teacher (−15.6 pp). Longer training or a different KD weight/temperature are untested.

ONNX (measured, 2026-12-11, Thor CPU, onnxruntime): bundle `exports/onnx/compressed_vit_tiny_d4_imagenet1k/`
(+ .tar.gz, 16 MB), `vit-ti-d4_teacherinit_{ce,kd-t4}_imagenet1k1000_s0.onnx`, fp32, 9.0 MB each. PyTorch vs ORT max
abs logit difference 2.2e-5 (B) and 1.9e-5 (D) on test images, argmax equal. ONNX test top-1 on all 50,000 images:
B 56.58 % (PyTorch bf16 on the A100: 56.60), D 54.38 % (54.32); top-5 79.98 / 78.97. The small differences come from
fp32 on the CPU versus bf16 on the GPU (≤ 30 images).

## R13. Candidate larger teachers on ImageNet-1k validation (measured, Thor, bf16, 2026-12-11)

Source: `experiments/_reference/imagenet1k_teachers_20261211/{deit_base,deit3_large}.json` (`scripts/evaluate.py
--model teacher --split test --complexity`, same 50,000 images as R10). Both are ImageNet-1k-only weights (`fb_in1k`).

| teacher | test top-1 | test top-5 | parameters | GMACs per image |
|---|---|---|---|---|
| DeiT-Tiny `deit_tiny_patch16_224.fb_in1k` (R10) | 72.19 | 91.10 | 5.7 M | 1.26 |
| DeiT-Base `deit_base_patch16_224.fb_in1k` | 81.96 | 95.75 | 86.6 M | 17.6 |
| DeiT-III Large `deit3_large_patch16_224.fb_in1k` | 84.77 | 97.04 | 304.4 M | 61.6 |

Purpose: choosing a stronger KD teacher for the 4-block Tiny student (R12), which still starts from DeiT-Tiny blocks
(`student.initialization.source`). Configs `configs/experiments/imagenet1k_finetune/tiny_big_teacher/` (not run).

## R14. Tiny d4 distilled from a larger teacher: DeiT-Base (measured, A100, 2026-12-11; n = 1)

Config `configs/experiments/imagenet1k_finetune/tiny_big_teacher/d4_D_deit_base.yaml`: identical to `tiny/d4_D`
(R12) except the KD teacher, DeiT-Base (R13). The student starts from the same DeiT-Tiny blocks 0, 4, 7, 11
(`student.initialization.source`; the 56 transferred tensors and their sources are identical to R12's D, checked in
`init_report.json`), seed 0, LR 2.5e-4, 30 epochs, KD 0.5 CE + 0.5 T²·KL with T = 4. One NVIDIA A100-PCIE-40GB, 12
cores, 11.1 min per epoch (data loading still the limit), 5 h 39 min. Commit `370ccd8` (adds `initialization.source`;
no other change to the training path since R12), working tree with two untracked archives only (empty
`git_diff.patch`). Run `imagenet1k_tiny_d4_D_kd_deit_base/20261211-152458_s0_aaf205`; table
`experiments/_aggregates/campaign4_tiny_d4_teachers/`.

| student (4 blocks, 2.16 M, starts from DeiT-Tiny blocks) | KD teacher (its test top-1) | best epoch | test top-1 | test top-5 | agreement with its teacher |
|---|---|---|---|---|---|
| B (R12) | none, labels only | 29 | **56.60** | **79.97** | 64.38 (with DeiT-Tiny) |
| D (R12) | DeiT-Tiny (72.20) | 30 | 54.32 | 78.97 | 62.75 |
| D-Base | DeiT-Base (81.97 on the A100; 81.96 on Thor) | 29 | 52.61 | 77.86 | 55.56 |

Hold-out top-1 at the end: B 59.9, D 57.8, D-Base 55.7; D-Base is below D at every epoch from epoch 1 (34.1 vs 35.3).

Findings (one seed per cell; preliminary):
1. **A stronger teacher made the student worse, not better**: D-Base is 1.71 pp below D and 3.99 pp below B. The
   order B > D > D-Base holds at every epoch after the first few.
2. With this recipe (30 epochs, half of the loss on the teacher's softened outputs at T = 4), logit KD hurts the
   4-block student on ImageNet-1k, and more so the further the teacher is from the student (DeiT-Base has 40× its
   parameters). This matches the "capacity gap" reported in the KD literature (hypothesis for this case; not tested
   here: smaller KD weight, T = 1 or 2, hard-label distillation, or much longer training).
3. The DeiT-III Large run (proposed in §10) is not in the archive and was not found in the campaign logs: not run.

