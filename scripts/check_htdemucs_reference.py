"""Check the HTDemucs MLX forward pass against the PyTorch network."""

import argparse
import json
import re
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch
from benchmark_htdemucs import (
    NATIVE,
    SNAPSHOT,
    SOURCES,
    config,
    fixture,
    forward,
    load,
    resample,
    sha,
    snr,
)
from demucs.htdemucs import HTDemucs
from demucs_mlx.mlx_transformer import resolve_attention_dtype
from safetensors.torch import load_file


def reference_model(snapshot, seconds):
    net = HTDemucs(**config(snapshot, seconds)).eval()
    tensors = {
        k.removeprefix("model_0."): v
        for k, v in load_file(snapshot / "htdemucs.safetensors").items()
    }
    modules = dict(net.named_modules())
    state = {}
    for name in net.state_dict():
        parent, attr = name.rsplit(".", 1)
        mod = modules[parent]
        key = re.sub(r"(dconv.layers\.\d+)\.", r"\1.layers.", parent)
        key = key.replace("self_attn", "attn")
        if attr.startswith("in_proj_"):
            parts = [
                tensors.pop(f"{key}.{q}_proj.{attr[8:]}")
                for q in ("query", "key", "value")
            ]
            state[name] = torch.cat(parts)
            continue
        if key.endswith("norm_out"):
            key += ".gn"
        conv = isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d))
        transposed = isinstance(
            mod, (torch.nn.ConvTranspose1d, torch.nn.ConvTranspose2d)
        )
        if conv or transposed:
            key += ".conv"
        tensor = tensors.pop(f"{key}.{attr}")
        if attr == "weight" and (conv or transposed):
            tensor = tensor.movedim(-1, 1)
            if transposed:
                tensor = tensor.transpose(0, 1)
        state[name] = tensor.contiguous()
    if tensors:
        raise ValueError(f"Unused tensors: {list(tensors)}")
    net.load_state_dict(state, strict=True)
    return net


def stage_profile(model, wave):
    """Time encoder, cross-transformer and decoder with two extra barriers."""
    block = type(model.crosstransformer)
    original = block.__call__
    marks = []

    def timed(module, spec, temporal):
        mx.eval(spec, temporal)
        marks.append(time.perf_counter())
        result = original(module, spec, temporal)
        mx.eval(*result)
        marks.append(time.perf_counter())
        return result

    rows = []
    with patch.object(block, "__call__", timed):
        for _ in range(4):
            marks[:] = [time.perf_counter()]
            forward(model, wave)
            marks.append(time.perf_counter())
            rows.append(np.diff(marks).tolist())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("music", type=Path)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    x = resample(fixture(args.music).sum(axis=0), True)
    report = {
        "torch": torch.__version__,
        "mlx": mx.__version__,
        "demucs_mlx": version("demucs-mlx"),
        "attention": str(resolve_attention_dtype(None)),
        "script_sha256": sha(Path(__file__)),
        "demucs": version("demucs"),
        "weights_sha256": sha(args.snapshot / "htdemucs.safetensors"),
        "music_sha256": sha(args.music),
        "windows": [],
    }
    for seconds in (7.8, 8):
        wave = x[:, : round(seconds * NATIVE)].copy()
        network = load(args.snapshot, seconds)
        y = forward(network, wave)
        model = reference_model(args.snapshot, seconds)
        with torch.inference_mode():
            ref = model(torch.from_numpy(wave[None]))[0].numpy()
        assert y.shape == ref.shape == (4, *wave.shape)
        report["windows"].append(
            {
                "seconds": seconds,
                "stage_seconds": stage_profile(network, wave),
                "snr_db": {k: snr(a, b) for k, a, b in zip(SOURCES, ref, y)},
                "max_abs": {
                    k: float(np.abs(a - b).max()) for k, a, b in zip(SOURCES, ref, y)
                },
            }
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
