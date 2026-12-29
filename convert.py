"""Convert CACM's light estimator to ONNX, with the large weights stored as float16.

    python convert.py --cacm path/to/CACM --checkpoint cacm_gehler_loo.pt --out cacm-fp16.onnx

The graph is one pass of the estimator. Input `image`: (1, 3, 224, 224) float32, a linear RGB picture
from 0 to 1. Output `light`: (1, 3), the color of the light. ImageNet scaling is inside the graph.
The weights turn back to float32 on load, so the math runs in full precision."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

SIZE = 224
SMALL = 4096  # weights up to this many values stay float32


class Estimator(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, image):
        return self.net((image - self.mean) / self.std)


def load(repo: Path, checkpoint: Path) -> Estimator:
    sys.path.insert(0, str(repo))
    from cacm.estimator import IlluminantEstimator

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = IlluminantEstimator(backbone=saved["config"]["backbone"], pretrained=False, img_size=SIZE)
    net.load_state_dict({k.removeprefix("module."): v for k, v in saved["model_state"].items()}, strict=True)
    return Estimator(net.eval()).eval()


def store_half(model: onnx.ModelProto) -> None:
    """Large float32 weights become float16 with a Cast back to float32 in front of the graph."""
    graph, casts, weights = model.graph, [], []
    for w in graph.initializer:
        if w.data_type == TensorProto.FLOAT and int(np.prod(w.dims)) > SMALL:
            half = numpy_helper.to_array(w).astype(np.float16)
            weights.append(numpy_helper.from_array(half, w.name + "_h"))
            casts.append(helper.make_node("Cast", [w.name + "_h"], [w.name], to=TensorProto.FLOAT))
        else:
            weights.append(w)
    nodes = list(graph.node)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(weights)
    graph.node.extend(casts + nodes)


def drop_notes(model: onnx.ModelProto) -> None:
    """The exporter notes stack traces, with this computer's folders, in every part of the graph."""
    graph = model.graph
    for part in (model, graph, *graph.node, *graph.initializer, *graph.input, *graph.output, *graph.value_info):
        del part.metadata_props[:]
        part.doc_string = ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cacm", type=Path, required=True, help="a checkout of github.com/NothingIknow/CACM")
    p.add_argument("--checkpoint", type=Path, required=True, help="cacm_gehler_loo.pt from its v1.0 release")
    p.add_argument("--out", type=Path, default=Path("cacm-fp16.onnx"))
    a = p.parse_args()

    net = load(a.cacm, a.checkpoint)
    example = torch.rand(1, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
    torch.onnx.export(net, (example,), a.out, input_names=["image"], output_names=["light"], opset_version=18, dynamo=True, external_data=False)

    model = onnx.load(a.out)
    store_half(model)
    drop_notes(model)
    helper.set_model_props(model, {
        "source": "https://github.com/NothingIknow/CACM (cacm_gehler_loo.pt), converted to ONNX, weights stored as float16",
        "license": "CACM: MIT. Backbone: DINOv3 License, https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md",
    })
    onnx.save(model, a.out)

    import onnxruntime as ort

    session = ort.InferenceSession(str(a.out), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        want = net(example).numpy()[0]
    got = session.run(None, {"image": example.numpy()})[0][0]
    cos = float(want @ got / (np.linalg.norm(want) * np.linalg.norm(got)))
    print(f"off by {np.degrees(np.arccos(min(cos, 1.0))):.4f} degrees")
    print(f"{a.out.stat().st_size} bytes, sha256 {hashlib.sha256(a.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
