# DistillLab ONNX models: small Vision Transformers compressed from {{TEACHER}} (layer pruning + fine-tuning, with or without distillation)

Exported on {{EXPORTED}}. These are image classifiers for the **10 Imagenette classes**: tench, English springer,
cassette player, chain saw, church, French horn, garbage truck, gas pump, golf ball, parachute. They do not
recognize other objects: any image gets one of these 10 labels.

## Quick start

```bash
pip install -r requirements.txt
python predict_onnx.py {{EXAMPLE}} my_photo.jpg
python predict_onnx.py {{EXAMPLE}} --info      # what is this model?
```

## Model names

`{{EXAMPLE}}` reads as:

| part | meaning |
|---|---|
| `vit-s` / `vit-ti` | Vision Transformer width: `s` = Small (384 channels, 6 attention heads, teacher DeiT-Small), `ti` = Tiny (192 channels, 3 heads, teacher DeiT-Tiny). A student keeps its teacher's width |
| `d6` | **depth**: the number of transformer blocks, here 6 (the teacher has 12) |
| `scratch` / `teacherinit` | the student started from random weights / from blocks copied from the teacher |
| `ce` / `kd-t4` | trained with the true labels only / with labels **plus** imitation of the teacher's outputs (distillation, temperature 4) |
| `imagenette10` | trained on Imagenette, 10 classes |
| `s0` | training seed (0, 1, 2, …): which of the repeated training runs this file comes from |

Each folder has `<name>.onnx` and `<name>.json`. **The .onnx file describes itself**: the name, depth, width,
parameters, training method, teacher, class names, preprocessing, test accuracy and source run are stored in its
metadata. Open it in [Netron](https://netron.app) (Model properties) or read
`onnxruntime.InferenceSession(path).get_modelmeta().custom_metadata_map`. The .json file adds the verification
results.

## Input and output

- Input `pixel_values`: float32 `[batch, 3, 224, 224]`, RGB. Resize the shorter side to 248 px (bicubic),
  center-crop 224×224, divide by 255, subtract mean `[0.485, 0.456, 0.406]`, divide by std `[0.229, 0.224, 0.225]`.
  `predict_onnx.py` does this for you.
- Output `logits`: float32 `[batch, 10]`. Apply softmax for probabilities. The class order is in the metadata (`class_names`).
- The batch size is dynamic. The opset is 18. The models run with onnxruntime (CPU or CUDA), and they can be
  converted to TensorRT.

## Which model to use

In the study the four training methods are called A–D: A = `scratch_ce`, B = `teacherinit_ce`,
C = `scratch_kd-t4`, D = `teacherinit_kd-t4`.

`teacherinit` models start from blocks copied from the teacher (layer pruning). `ce` models are then fine-tuned on
the labels only, **without** a distillation loss. Only `kd-t4` models are distilled (they also learn to match the
teacher's softened outputs, temperature 4).

Use the `teacherinit` models. The `scratch` models (A, C) are baselines for comparison and are far less accurate
(see the table).
Fewer blocks means faster and less accurate. Single-image inference time falls roughly in proportion to depth
(a 6-block student is ~1.8× faster than a 12-block model on a Jetson AGX Thor, eager PyTorch).
The accuracies below are on the 3,925-image Imagenette validation set (used as the test set). A single training run
varies by about ±0.1–0.7 % between seeds, so differences smaller than that are not meaningful.
{{NOTE}}
{{MODEL_TABLE}}

"PyTorch" is the accuracy measured in training. "ONNX" is the same test set run through the exported file with
onnxruntime. "max abs diff" is the largest difference in logits between PyTorch and ONNX on test images.

## Licenses

The teacher, {{TEACHER}} (Facebook AI), is Apache-2.0. The training data is Imagenette (fast.ai), a subset
of ImageNet. ImageNet's terms restrict it to non-commercial research use, so treat these models the same way
unless you check otherwise.
