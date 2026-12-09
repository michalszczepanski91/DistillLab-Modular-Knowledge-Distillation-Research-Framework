# References

Every arXiv identifier below was checked against the arXiv API (export.arxiv.org) on 2026-12-07: the identifier,
first author, year and title match. Venues are given only where we are certain of them.

## Knowledge distillation foundations
- G. Hinton, O. Vinyals, J. Dean. *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531, 2015. (Soft targets, temperature, T² scaling.)
- A. Romero et al. *FitNets: Hints for Thin Deep Nets*. arXiv:1412.6550, 2014. (Intermediate-feature hints with a regressor.)
- S. Zagoruyko, N. Komodakis. *Paying More Attention to Attention: Improving the Performance of Convolutional Neural Networks via Attention Transfer*. arXiv:1612.03928, 2016.
- W. Park et al. *Relational Knowledge Distillation*. arXiv:1904.05068, 2019.
- F. Tung, G. Mori. *Similarity-Preserving Knowledge Distillation*. arXiv:1907.09682, 2019.
- J. H. Cho, B. Hariharan. *On the Efficacy of Knowledge Distillation*. arXiv:1910.01348, 2019. (Teacher–student capacity gap.)
- S.-I. Mirzadeh et al. *Improved Knowledge Distillation via Teacher Assistant*. arXiv:1902.03393, 2019.
- S. Stanton et al. *Does Knowledge Distillation Really Work?* arXiv:2106.05945, 2021. (Fidelity vs. generalization: motivates the teacher-agreement metric.)
- L. Beyer et al. *Knowledge distillation: A good teacher is patient and consistent*. arXiv:2106.05237, 2021. (Same augmented views for teacher and student, long schedules.)

## Transformers and depth compression
- A. Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. arXiv:2010.11929, 2020.
- H. Touvron et al. *Training data-efficient image transformers & distillation through attention* (DeiT). arXiv:2012.12877, 2020. (Teacher checkpoint source.)
- V. Sanh et al. *DistilBERT, a distilled version of BERT*. arXiv:1910.01108, 2019. (Students initialized from every other teacher layer: depth-reduction precedent.)
- X. Jiao et al. *TinyBERT: Distilling BERT for Natural Language Understanding*. arXiv:1909.10351, 2019. (Uniform layer mapping, hidden-state and attention losses.)
- W. Wang et al. *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*. arXiv:2002.10957, 2020.
- A. Fan et al. *Reducing Transformer Depth on Demand with Structured Dropout* (LayerDrop). arXiv:1909.11556, 2019.
- G. Huang et al. *Deep Networks with Stochastic Depth*. arXiv:1603.09382, 2016.

## Vision Transformer distillation
- Z. Hao et al. *Learning Efficient Vision Transformers via Fine-Grained Manifold Distillation*. arXiv:2107.01378, 2021.
- K. Wu et al. *TinyViT: Fast Pretraining Distillation for Small Vision Transformers*. arXiv:2207.10666, 2022.
- Z. Yang et al. *ViTKD: Practical Guidelines for ViT feature knowledge distillation*. arXiv:2209.02432, 2022.

## Software and data
- R. Wightman. *PyTorch Image Models (timm)*. https://github.com/huggingface/pytorch-image-models. Version 1.0.31 is used.
- Imagenette, fast.ai. https://github.com/fastai/imagenette (imagenette2-320 archive, sha256 in README.md).
