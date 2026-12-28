"""Check saved MLX predictions against the pinned upstream CPU forward pass."""

import argparse
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torchaudio
from benchmark_bandit import CHUNK, SNAPSHOT, STEMS, fixture, sha, snr
from safetensors.torch import load_file

REV = "d5563d9031e95fdaa3e5a73d5020b9a0df61adb6"


def reference(checkout, snapshot, audio):
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True)
    if rev.strip() != REV:
        raise ValueError(f"Expected upstream revision {REV}")
    sys.path.insert(0, str(checkout.resolve()))
    # The upstream base only calls super().__init__(). Avoid the training stack.
    sys.modules["pytorch_lightning"] = types.SimpleNamespace(
        LightningModule=torch.nn.Module
    )
    from src.models.bandit.bandit import Bandit

    cfg = json.loads((snapshot / "config.json").read_text())
    keys = (
        "in_channels",
        "stems",
        "n_bands",
        "n_sqm_modules",
        "emb_dim",
        "rnn_dim",
        "bidirectional",
        "rnn_type",
        "mlp_dim",
        "hidden_activation",
        "complex_mask",
        "use_freq_weights",
        "n_fft",
        "win_length",
        "hop_length",
        "center",
        "normalized",
        "pad_mode",
    )
    net = Bandit(fs=cfg["sample_rate"], **{k: cfg[k] for k in keys}).eval()
    weights = load_file(snapshot / "model.safetensors")
    # Upstream registers the same per-band layers twice under 'combined'.
    for k in net.state_dict():
        if ".combined." in k and k.startswith("mask_estim."):
            prefix, suffix = k.split(".combined.")
            n, key = suffix.split(".", 1)
            name = ("norm", "hidden", "output")[int(n)]
            weights[k] = weights[f"{prefix}.{name}.{key}"]
    net.load_state_dict(weights, strict=True)
    with torch.inference_mode():
        result = net({"mixture": {"audio": torch.from_numpy(audio[:, None, :])}})[
            "estimates"
        ]
    return np.stack([result[k]["audio"][:, 0].numpy() for k in STEMS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("music", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ref = reference(
        args.checkout, args.snapshot, fixture(args.music).sum(axis=0)[:, :CHUNK]
    )
    pred = np.load(args.prediction)
    assert pred.shape == ref.shape == (3, 2, CHUNK)
    metrics = {
        "revision": REV,
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "weights_sha256": sha(args.snapshot / "model.safetensors"),
        "music_sha256": sha(args.music),
        "prediction_sha256": sha(args.prediction),
        "reference_sha256": hashlib.sha256(ref.tobytes()).hexdigest(),
        "snr_db": {k: snr(x, y) for k, x, y in zip(STEMS, ref, pred)},
        "max_abs": {k: float(np.abs(x - y).max()) for k, x, y in zip(STEMS, ref, pred)},
    }
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
