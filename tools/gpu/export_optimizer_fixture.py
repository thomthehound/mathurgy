"""Export a single-block graph optimizer checkpoint and CPU reference trajectory."""
import argparse
import struct
from pathlib import Path

import torch
import torch.nn.functional as F


def export(checkpoint, output, state_key, rows, steps):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state_key is not None:
        state = state[state_key]
    width = state["input_encoder.0.weight"].shape[0]
    if not 1 <= width <= 65535 or not 1 <= rows <= 65535 or not 1 <= steps <= 32:
        raise ValueError("unsupported fixture dimensions")
    spec = [
        ("input_encoder.0", 9, width),
        ("input_encoder.2", width, width),
        ("blocks.0.projection", width, width),
        ("blocks.0.mlp.0", width, 4 * width),
        ("blocks.0.mlp.2", 4 * width, width),
        ("blocks.0.norm1", None, width),
        ("blocks.0.norm2", None, width),
        ("output_norm", None, width),
        ("direction_head.0", width, width),
        ("direction_head.2", width, 3),
        ("scale_head.0", width, width),
        ("scale_head.2", width, 3),
    ]
    expected_keys = {f"{name}.{suffix}" for name, _, _ in spec for suffix in ("weight", "bias")}
    if set(state) != expected_keys:
        raise ValueError("checkpoint must contain exactly the single-block optimizer parameters")
    weights = {}
    for name, k, n in spec:
        w, b = (state[f"{name}.{suffix}"].detach().float().contiguous()
                for suffix in ("weight", "bias"))
        if tuple(w.shape) != ((n,) if k is None else (n, k)) or tuple(b.shape) != (n,):
            raise ValueError(f"invalid shape for {name}")
        if not torch.isfinite(w).all() or not torch.isfinite(b).all():
            raise ValueError(f"nonfinite parameters for {name}")
        weights[name] = w, b

    def linear(x, name):
        return F.linear(x, *weights[name])

    def norm(x, name):
        return F.layer_norm(x, (width,), *weights[name], eps=1e-5)

    offsets = [0]
    neighbors = []
    for row in range(rows):
        degree = 0 if row == 0 and rows > 1 else 257 if row == 1 else 1 + row % 5
        neighbors.extend((row + 3 * j) % rows for j in range(degree))
        offsets.append(len(neighbors))
    indices = torch.tensor(neighbors, dtype=torch.long)
    row_ptr = torch.tensor(offsets, dtype=torch.long)
    mask = torch.arange(rows) % 7 == 0
    components = torch.arange(rows * 3).reshape(rows, 3)
    old_log = torch.tensor([-19.75, -8., -3.], dtype=torch.float32)
    previous_gradient = ((components % 13 - 6).float() / 32)
    previous_update = (components % 11 - 5).float() * old_log.exp() / 8
    tiny = torch.finfo(torch.float32).tiny

    def write_f32(file, tensor):
        if not torch.isfinite(tensor).all():
            raise ValueError("nonfinite fixture data")
        file.write(tensor.contiguous().numpy().astype("<f4", copy=False).tobytes())

    def write_u32(file, values):
        file.write(torch.as_tensor(values, dtype=torch.int64).numpy().astype("<u4").tobytes())

    with torch.no_grad(), output.open("wb") as file:
        file.write(struct.pack("<4s4I", b"MGOP", rows, width, len(neighbors), steps))
        for name, k, _ in spec:
            w, b = weights[name]
            write_f32(file, w if k is None else w.T)
            write_f32(file, b)
        write_u32(file, offsets)
        write_u32(file, neighbors)
        write_u32(file, mask)
        write_f32(file, previous_gradient)
        write_f32(file, previous_update)
        write_f32(file, old_log)
        for iteration in range(steps):
            gradient = ((components * 17 + iteration * 5 + components // 7) % 31 - 15).float() / 16
            raw = gradient.masked_fill(mask[:, None], 0)
            peak = raw.abs().amax()
            scaled = raw / torch.where(peak > 0, peak, 1.)
            rms = (peak * (scaled.square().sum() / max(3 * int((~mask).sum()), 1))
                   .clamp_min(tiny).sqrt()).clamp_min(tiny)
            features = torch.cat((
                10 * torch.tanh(raw / rms / 10),
                10 * torch.tanh(previous_gradient.masked_fill(mask[:, None], 0) / rms / 10),
                10 * torch.tanh(previous_update.masked_fill(mask[:, None], 0) / old_log.exp().clamp_min(tiny) / 10),
            ), dim=-1)
            x = linear(F.silu(linear(features, "input_encoder.0")), "input_encoder.2")
            mean = F.embedding_bag(indices, norm(x, "blocks.0.norm1"), row_ptr,
                                   mode="mean", include_last_offset=True)
            x = x + linear(mean, "blocks.0.projection")
            x = x + linear(F.gelu(linear(norm(x, "blocks.0.norm2"), "blocks.0.mlp.0")),
                           "blocks.0.mlp.2")
            x = norm(x, "output_norm")
            direction = torch.tanh(linear(F.silu(linear(x, "direction_head.0")), "direction_head.2"))
            logits = linear(F.silu(linear(x.mean(dim=0, keepdim=True), "scale_head.0")), "scale_head.2")[0]
            old_log = (old_log + 2 * torch.tanh(logits / 2) - 1).clamp_min(-20)
            proposal = direction * old_log.exp()
            write_f32(file, gradient)
            write_f32(file, raw)
            write_f32(file, proposal)
            write_f32(file, old_log)
            previous_gradient, previous_update = raw, proposal
    print(f"Exported {rows} rows, width {width}, {steps} steps to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--state-key", help="explicit key containing the parameter dictionary")
    parser.add_argument("--rows", type=int, default=257)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.state_key, args.rows, args.steps)
