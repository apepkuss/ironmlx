#!/usr/bin/env python3
"""Regenerate the synthetic tiny model and its reference outputs.

Runs the official `transformers` Muse Glimmer decoder layers and vision tower
(transformers 5.15.0.dev0, float32 on CPU) the way the 1.5 configuration asks
for: per-layer RoPE bases, and the position table read at (row, column). The
weights are random; no checkpoint weights are included.
"""
import json
from pathlib import Path

import torch
import transformers.models.muse_glimmer.modeling_muse_glimmer as mm
from safetensors.torch import save_file
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)

root = Path(__file__).parent
raw = json.loads((root / "config.json").read_text())
text = MuseGlimmerTextConfig(**raw["text_config"])
text._attn_implementation = "sdpa"
torch.manual_seed(15)
weights, reference = {}, {}


def random(name, shape, scale):
    weights[name] = torch.randn(shape) * scale
    return weights[name]


def fill(module, prefix):
    state = {}
    for name, value in module.state_dict().items():
        one = value.ndim == 1
        state[name] = random(prefix + name, value.shape, 0.1 if one else value.shape[-1] ** -0.5)
        if one and not name.endswith("bias"):
            state[name] += 1
    module.load_state_dict(state)
    return module.float().eval()


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def mask(n, window):
    d = torch.arange(n)[:, None] - torch.arange(n)[None]
    return ((d >= 0) & (d < window))[None, None]


with torch.no_grad():
    prefix = "language_model.model."
    vocab, width = text.vocab_size, text.hidden_size
    ids = torch.arange(20) * 7 % vocab
    embed = random(prefix + "embed_tokens.weight", (vocab, width), 0.5)
    x = rms(embed[ids][None], text.rms_norm_eps)
    rope = mm.MuseGlimmerTextRotaryEmbedding(text)
    for i in range(text.num_hidden_layers):
        layer = fill(mm.MuseGlimmerTextDecoderLayer(text, i), f"{prefix}layers.{i}.")
        full = text.layer_types[i] == "full_attention"
        positions = rope(x, torch.arange(len(ids))[None]) if raw["text_config"]["layer_rope_theta"][i] else None
        x = layer(x, position_embeddings=positions, attention_mask=mask(len(ids), len(ids) if full else text.sliding_window))
        x = x[0] if isinstance(x, tuple) else x
    x = rms(x, text.rms_norm_eps) * (random(prefix + "norm.weight", (width,), 0.1).add_(1))
    x = x @ random("language_model.lm_head.weight", (vocab, width), 0.5).T * text.output_multiplier
    cap = text.final_logit_softcapping
    reference["ids"] = ids.int()
    reference["logits"] = torch.tanh(x / cap) * cap

    vision = dict(raw["vision_config"], rope_parameters={"rope_type": "axial", "rope_theta": 10000.0})
    vision.pop("model_type")
    vision = MuseGlimmerVisionConfig(**vision)
    vision._attn_implementation = "sdpa"
    transposed = mm.get_vision_interpolation_indices_and_weights
    mm.get_vision_interpolation_indices_and_weights = lambda grid, **k: transposed(grid[:, [0, 2, 1]], **k)
    tower = fill(mm.MuseGlimmerVisionModel(vision), "vision_tower.")
    rows, cols = 6, 10
    # One still image: both frames of each temporal patch are the same.
    frame = torch.randn(rows * cols, 3 * vision.patch_size**2)
    pixels = torch.cat([frame] * vision.patch_temporal, dim=1)
    y = tower(pixels, torch.tensor([[1, rows, cols]])).last_hidden_state
    merged, projector = vision.hidden_size * vision.merge_size**2, raw["projector_hidden_size"]
    for name, shape in {"vision_adapter.fc1": (projector, merged), "vision_adapter.fc2": (projector, projector)}.items():
        y = torch.nn.functional.gelu(y @ random(name + ".weight", shape, shape[1] ** -0.5).T)
    y = y @ random("vision_projection.weight", (width, projector), projector**-0.5).T
    reference["pixels"] = frame
    reference["vision"] = rms(y, 1e-5)

save_file({k: v.contiguous() for k, v in weights.items()}, root / "model.safetensors")
save_file({k: v.contiguous() for k, v in reference.items()}, root / "reference.safetensors")
print({k: tuple(v.shape) for k, v in reference.items()}, len(weights))
