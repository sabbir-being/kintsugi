"""Build the model files Kintsugi loads in the browser.

Usage: python3 tools/convert_models.py <downloads dir> <output dir>

- realesr-general-x4v3.pth (Real-ESRGAN, BSD-3) is rebuilt as an ONNX graph.
- GFPGAN v1.4 and DDColor ONNX files have their weights stored as float16 to halve
  the download. A Cast node turns each weight back into float32 when the model
  loads, so the maths still runs in float32 on every device.
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pth_reader import load_pth  # noqa: E402


def build_realesrgan(pth_path, out_path):
    sd = load_pth(pth_path)
    sd = sd.get("params_ema", sd.get("params", sd))
    inits, nodes = [], []
    x = "input"
    idx = 0
    n_conv = 0
    while f"body.{idx}.weight" in sd:
        w = sd[f"body.{idx}.weight"]
        if w.ndim == 4:
            wn, bn = f"conv{n_conv}_w", f"conv{n_conv}_b"
            inits += [numpy_helper.from_array(w, wn), numpy_helper.from_array(sd[f"body.{idx}.bias"], bn)]
            out = f"conv{n_conv}"
            nodes.append(helper.make_node("Conv", [x, wn, bn], [out], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
            n_conv += 1
        else:
            sn = f"prelu{idx}_slope"
            inits.append(numpy_helper.from_array(w.reshape(-1, 1, 1), sn))
            out = f"prelu{idx}"
            nodes.append(helper.make_node("PRelu", [x, sn], [out]))
        x = out
        idx += 1
    nodes.append(helper.make_node("DepthToSpace", [x], ["shuffled"], blocksize=4, mode="CRD"))
    inits.append(numpy_helper.from_array(np.array([1, 1, 4, 4], dtype=np.float32), "scales"))
    nodes.append(helper.make_node("Resize", ["input", "", "scales"], ["base"], mode="nearest",
                                  coordinate_transformation_mode="asymmetric", nearest_mode="floor"))
    nodes.append(helper.make_node("Add", ["shuffled", "base"], ["output"]))
    graph = helper.make_graph(
        nodes, "realesr_general_x4v3",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "H", "W"])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, out_path)


def store_weights_fp16(src, dst, min_size=1024):
    model = onnx.load(src)
    graph = model.graph
    casts, new_inits = [], []
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if init.data_type == TensorProto.FLOAT and arr.size >= min_size:
            half = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
            new_inits.append(half)
            casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT))
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.save(model, dst)


def main(src_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    build_realesrgan(os.path.join(src_dir, "realesr-general-x4v3.pth"), os.path.join(out_dir, "realesrgan-general-x4v3.onnx"))
    store_weights_fp16(os.path.join(src_dir, "gfpgan_1.4.onnx"), os.path.join(out_dir, "gfpgan-1.4.onnx"))
    store_weights_fp16(os.path.join(src_dir, "ddcolor.onnx"), os.path.join(out_dir, "ddcolor.onnx"))
    with open(os.path.join(src_dir, "yunet_2023_mar.onnx"), "rb") as f, open(os.path.join(out_dir, "yunet-2023mar.onnx"), "wb") as g:
        g.write(f.read())
    for name in sorted(n for n in os.listdir(out_dir) if n.endswith(".onnx")):
        print(f"{name}: {os.path.getsize(os.path.join(out_dir, name)) / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
