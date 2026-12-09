# Research questions, hypotheses and publication directions

Everything here is a **hypothesis or direction**, not a result. Validated findings go to RESULTS.md and must cite runs.

## RQ1: How do initialization and distillation interact under depth reduction?
Conditions A–D at depths 12, 8, 6 and 4 separate two sources of teacher knowledge: weights (initialization) and
outputs (KD). Their interaction can be estimated as (D − B) − (C − A).
- *H1a.* For small datasets, teacher-weight initialization (B) gives a larger gain than logit KD alone (C).
  A randomly initialized ViT cannot learn good representations from about 8.5k images.
- *H1b.* The extra gain of KD over teacher initialization, D − B, grows as depth shrinks. The more blocks are
  removed, the further the initialized student is from the teacher's function, and the more an explicit
  functional target helps.
- *H1c.* At depth 12 (control), B ≈ D ≈ teacher. Any drop measures how much the recipe harms (forgets) a converged model.

## RQ2: Which teacher blocks should initialize a shallow student?
Compare linspace, end-aligned, start-aligned, first-K, last-K and searched mappings at fixed depth.
- *H2.* Keeping the first block is important, because it matches the transferred patch and position embeddings.
  Keeping the last block also helps, because it matches the transferred final norm and head. If so, `linspace` > `start_aligned` > `last_k`.
- Related: is accuracy right after initialization, before any training, a cheap proxy for the final accuracy?
  The pipeline can measure it with `scripts/evaluate.py` on the initialized student.

## RQ3: Does distillation make shallow students more faithful than accurate?
Teacher agreement versus top-1 accuracy (Stanton et al. 2021). Does KD raise agreement more than accuracy, and
how does the gap change with depth and temperature?

## RQ4: Feature-level distillation for depth-compressed ViTs (M4)
- Which layer mapping works better for feature losses: the same mapping as the initialization, or an independent one?
- CLS-token versus patch-token losses, and how they interact with the class-token pooling.
- *H4.* With teacher initialization, feature losses on the mapped blocks preserve the representation and act like a
  regularizer, which helps the shallowest students most.

## RQ5: Student architecture optimization
For a fixed MAC or latency budget, which mix of depth, width and heads distils best? This needs width transfer,
i.e. selecting subsets of channels and heads, which is beyond the current tensor-copy transfer.

## RQ6: Compression interactions and deployment (M5–M6)
Does KD make students more robust to post-training int8 or fp8 quantization? Does the ranking of students by
accuracy per GMAC hold for measured latency and energy on Jetson Orin and Thor with TensorRT?

## Possible publication directions
1. *A controlled study of weight inheritance versus output distillation for depth-reduced Vision Transformers*
   (RQ1–RQ3), with several seeds, ImageNet-1k and Imagenette, and fixed recipes.
2. *Layer-selection strategies for initializing shallow ViTs from deep teachers* (RQ2, RQ4).
3. *Accuracy–latency–energy trade-offs of distilled ViTs on embedded GPUs* (RQ6), using the M6 benchmarking protocol.
