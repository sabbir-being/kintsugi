"""Export the two damage-repair models to ONNX. Needs PyTorch (CPU is fine).

Usage: python tools/export_damage_models.py <downloads dir> <output dir>

- Scratch finder: the scratch detection U-Net from Microsoft's "Bringing Old Photos
  Back to Life" (MIT licence). The network below is a copy of its definition.
- Gap filler: MI-GAN 512 (Picsart AI Research, MIT licence for code and weights).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---- Scratch detection U-Net, from microsoft/Bringing-Old-Photos-Back-to-Life (MIT) ----

class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        a = np.array([1.0, 2.0, 1.0])
        filt = torch.Tensor(a[:, None] * a[None, :])
        filt = filt / torch.sum(filt)
        self.register_buffer("filt", filt[None, None, :, :].repeat((channels, 1, 1, 1)))
        self.pad = nn.ReflectionPad2d([1, 1, 1, 1])

    def forward(self, x):
        return F.conv2d(self.pad(x), self.filt, stride=2, groups=x.shape[1])


class UNetConvBlock(nn.Module):
    def __init__(self, conv_num, in_size, out_size):
        super().__init__()
        block = []
        for _ in range(conv_num):
            block += [nn.ReflectionPad2d(1), nn.Conv2d(in_size, out_size, 3), nn.BatchNorm2d(out_size), nn.LeakyReLU(0.2, True)]
            in_size = out_size
        self.block = nn.Sequential(*block)

    def forward(self, x):
        return self.block(x)


class UNetUpBlock(nn.Module):
    def __init__(self, conv_num, in_size, out_size):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(mode="bilinear", scale_factor=2, align_corners=False),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_size, out_size, 3),
        )
        self.conv_block = UNetConvBlock(conv_num, in_size, out_size)

    def forward(self, x, bridge):
        return self.conv_block(torch.cat([self.up(x), bridge], 1))


class ScratchUNet(nn.Module):
    def __init__(self, depth=4, conv_num=2, wf=6):
        super().__init__()
        self.first = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(1, 2 ** wf, 7), nn.LeakyReLU(0.2, True))
        prev = 2 ** wf
        self.down_path = nn.ModuleList()
        self.down_sample = nn.ModuleList()
        for i in range(depth):
            self.down_sample.append(nn.Sequential(
                nn.ReflectionPad2d(1), nn.Conv2d(prev, prev, 3), nn.BatchNorm2d(prev), nn.LeakyReLU(0.2, True), Downsample(prev),
            ))
            self.down_path.append(UNetConvBlock(conv_num, prev, 2 ** (wf + i + 1)))
            prev = 2 ** (wf + i + 1)
        self.up_path = nn.ModuleList()
        for i in reversed(range(depth)):
            self.up_path.append(UNetUpBlock(conv_num, prev, 2 ** (wf + i)))
            prev = 2 ** (wf + i)
        self.last = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(prev, 1, 3))

    def forward(self, x):
        x = self.first(x)
        blocks = []
        for down, block in zip(self.down_sample, self.down_path):
            blocks.append(x)
            x = block(down(x))
        for i, up in enumerate(self.up_path):
            x = up(x, blocks[-i - 1])
        # Chance that each pixel is a scratch, 0..1
        return torch.sigmoid(self.last(x))


def export_scratch_finder(ckpt_path, out_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt)
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model = ScratchUNet()
    model.load_state_dict(state)
    model.eval()
    x = torch.zeros(1, 1, 256, 256)
    torch.onnx.export(
        model, x, out_path, input_names=["input"], output_names=["output"], opset_version=17,
        dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}}, dynamo=False,
    )


def export_gap_filler(traced_path, out_path):
    from migan_inference import Generator
    from pth_reader import load_torchscript_weights

    weights = load_torchscript_weights(traced_path)
    model = Generator(resolution=512)
    state = model.state_dict()

    # The traced file was made with a slightly older version of the network: its upsampler
    # spreads pixels out with a fixed transposed convolution ("insert_zeros", weight
    # [[1, 0], [0, 0]]), where the published code multiplies by a fixed pattern ("filter_const").
    # Both do the same thing, so check the fixed weights and keep the code's own pattern.
    pattern = np.array([[1, 0], [0, 0]], dtype=np.float32)
    for k in [k for k in weights if ".insert_zeros." in k]:
        if not np.array_equal(weights[k], np.broadcast_to(pattern, weights[k].shape)):
            raise RuntimeError(f"Unexpected values in {k}")
        del weights[k]
    computed = [k for k in state if k.endswith(".filter_const")]

    missing = [k for k in state if k not in weights and k not in computed]
    extra = [k for k in weights if k not in state]
    if missing or extra:
        raise RuntimeError(f"MI-GAN weights don't match the network. Missing: {missing[:5]} Extra: {extra[:5]}")
    loaded = {k: torch.from_numpy(weights[k].copy()).reshape(state[k].shape) for k in state if k not in computed}
    loaded.update({k: state[k] for k in computed})
    model.load_state_dict(loaded)
    model.eval()
    # Input: [mask - 0.5, photo * mask] where mask is 1 for good pixels and 0 for damage,
    # and the photo is scaled to -1..1. Output: the filled photo, -1..1.
    x = torch.zeros(1, 4, 512, 512)
    torch.onnx.export(model, x, out_path, input_names=["input"], output_names=["output"], opset_version=17, dynamo=False)


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    from convert_models import store_weights_fp16

    for name, export, source in (
        ("scratch-detect.onnx", export_scratch_finder, "bopb_detection.pt"),
        ("migan-512.onnx", export_gap_filler, "migan_traced.pt"),
    ):
        full = os.path.join(out, name + ".fp32")
        export(os.path.join(src, source), full)
        # Half-size download, same maths (see convert_models.py).
        store_weights_fp16(full, os.path.join(out, name))
        os.remove(full)
    for n in ("scratch-detect.onnx", "migan-512.onnx"):
        print(f"{n}: {os.path.getsize(os.path.join(out, n)) / 1e6:.1f} MB")
