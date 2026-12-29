# cacm-onnx

[CACM](https://github.com/NothingIknow/CACM), a white balance model, converted to ONNX. It runs without PyTorch.

The converted model is on the [Releases](../../releases) page: `cacm-fp16.onnx`, 607 MB.

| | |
|---|---|
| Source | `cacm_gehler_loo.pt` from CACM's v1.0 release |
| SHA-256 of the source | `f101c765fb1dab9f3a8c535981636a4f24685fd4fa23b9098f35ce4ddfc56a2f` |
| SHA-256 of `cacm-fp16.onnx` | `4693c066166d9ff04ae8ddfc30a265f3a844f88e9e3785b9432f12f7199978ee` |

What changed: the format, and the large weights are stored as 16-bit floats. They turn back into 32-bit floats when the model loads. On 24 photos its answers were within 0.024 degrees of the original.

## Use

- Input `image`: `(1, 3, 224, 224)` float32: one picture, RGB, 224 × 224. It must be **linear** (no gamma) and divided by its largest value.
- Output `light`: `(1, 3)`: the RGB color of the light for that picture, for one pass.

The first `1` is the number of pictures. This file takes one at a time.

CACM runs three passes. Each one divides the light found so far out of the picture, and the three lights multiply into the answer:

```python
import numpy as np, onnxruntime as ort

session = ort.InferenceSession("cacm-fp16.onnx")
light = np.ones(3) / 3
for _ in range(3):
    step = session.run(None, {"image": np.clip(x / x.max(), 0, 1).astype(np.float32)})[0][0]
    step = step / step.sum()
    light = light * step / (light * step).sum()
    x = np.clip(x / step[None, :, None, None], 0, None)
```

## Convert it yourself

```bash
pip install torch torchvision timm onnx onnxscript onnxruntime
git clone https://github.com/NothingIknow/CACM
curl -LO https://github.com/NothingIknow/CACM/releases/download/v1.0/cacm_gehler_loo.pt
python convert.py --cacm CACM --checkpoint cacm_gehler_loo.pt --out cacm-fp16.onnx
```

## Licenses

- CACM, its weights and this script: [MIT](licenses/CACM-MIT.txt), Copyright (c) 2027 CACM Authors.
- CACM contains weights derived from Meta's DINOv3, so the model file is also under the [DINOv3 License](licenses/DINOV3.md). You accept it by using or sharing the file, and you must pass on a copy of it.
