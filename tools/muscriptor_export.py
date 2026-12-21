#!/usr/bin/env python3
"""Export MuScriptor to SmeggingTrack's ONNX layout, with a batch dimension in the decoder.

  cond.onnx      audio f32[1,80000] (5 s, 16 kHz) + instrument i64[1,K] + dataset i64[1,1]
                 -> prefix f32[1, 501+1+K, dim]   (log-mel front end inside the graph)
  lm-int8.onnx   tokens i64[B,S] + prefix f32[B,P,dim] + past_k/past_v f32[L,B,T,H,64]
                 -> logits f32[B,card] (last position) + present_k/present_v f32[L,B,T+P+S,H,64]
                 B rows decode together (beams, CFG); all rows share T. INT8 weights, LM head fp32.

Follows the upstream model code (github.com/muscriptor/muscriptor, MIT). Run from a venv with
torch, onnx, onnxruntime, numpy, einops, safetensors, mido, soundfile, packaging, huggingface_hub:

  python muscriptor_export.py --size small --checkpoint model.safetensors --reference <clone> --out <dir>
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn

SEGMENT = 80_000
N_FFT = 2048
HOP = 160
N_FREQ = N_FFT // 2 + 1
FRAMES = SEGMENT // HOP + 1  # 501


class Conditioner(nn.Module):
    """Audio + instrument + dataset -> decoder prefix, as upstream's condition provider."""

    def __init__(self, lm):
        super().__init__()
        cps = lm.condition_provider.conditioners
        wav = cps["self_wav"]
        self.proj = wav.output_proj
        self.inst = cps["instrument_group"].embed
        self.data = cps["dataset_name"].embed
        self.eps = wav.eps
        # The checkpoint's own STFT window and mel bank (they differ slightly from textbook ones).
        window = wav.mel_spec_transform.spectrogram.window.detach().double()
        n = torch.arange(N_FFT, dtype=torch.float64)
        k = torch.arange(N_FREQ, dtype=torch.float64)
        ang = 2 * math.pi * k[:, None] * n[None, :] / N_FFT
        dft = torch.cat([window * torch.cos(ang), -window * torch.sin(ang)], 0)
        self.register_buffer("dft", dft.float().unsqueeze(1))
        self.register_buffer("fb", wav.mel_spec_transform.mel_scale.fb.detach().clone())

    def forward(self, audio, instrument, dataset):
        x = F.pad(audio.unsqueeze(1), (N_FFT // 2, N_FFT // 2), mode="reflect")
        spec = F.conv1d(x, self.dft, stride=HOP)
        re, im = spec[:, :N_FREQ], spec[:, N_FREQ:]
        mel = torch.matmul(torch.sqrt(re * re + im * im).transpose(1, 2), self.fb)
        emb = self.proj(torch.log(mel + self.eps))
        # Length mask: frames >= 80000/160 are zeroed (the last of 501).
        emb = emb * (torch.arange(FRAMES) < SEGMENT // HOP).to(emb.dtype).view(1, -1, 1)
        # Class ids: tokenize adds 1, the embedding adds 1 more (-1 = "none" -> row 1).
        return torch.cat([emb, self.data(dataset + 2), self.inst(instrument + 2)], dim=1)


class Decoder(nn.Module):
    """One decoder step for B rows with an explicit KV cache; positions continue from T."""

    def __init__(self, lm, heads: int):
        super().__init__()
        self.lm = lm
        self.heads = heads

    def forward(self, tokens, prefix, past_k, past_v):
        lm = self.lm
        x = torch.cat([prefix.to(torch.float32), lm.emb(tokens)], dim=1)  # [B, n, dim]
        b, n, dim = x.shape[0], x.shape[1], x.shape[2]
        past = past_k.shape[2]
        h = self.heads
        dh = dim // h

        pos = (torch.arange(n) + past).view(1, -1, 1).float()
        half = dim // 2
        adim = torch.arange(half, dtype=torch.float32).view(1, 1, -1)
        phase = pos / (10000.0 ** (adim / (half - 1)))
        x = x + torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)

        blocked = torch.arange(past + n).view(1, -1) > (torch.arange(n) + past).view(-1, 1)
        ks, vs = [], []
        for i, layer in enumerate(lm.transformer.layers):
            attn = layer.self_attn
            qkv = F.linear(layer.norm1(x), attn.in_proj_weight).reshape(b, n, 3, h, dh)
            k_all = torch.cat([past_k[i], qkv[:, :, 1]], dim=1)  # [B, T', h, dh]
            v_all = torch.cat([past_v[i], qkv[:, :, 2]], dim=1)
            ks.append(k_all)
            vs.append(v_all)
            q = qkv[:, :, 0].transpose(1, 2)  # [B, h, n, dh]
            scores = torch.matmul(q, k_all.permute(0, 2, 3, 1)) / math.sqrt(dh)
            scores = scores.masked_fill(blocked, float("-inf"))
            out = torch.matmul(torch.softmax(scores, dim=-1), v_all.transpose(1, 2))
            x = x + attn.out_proj(out.transpose(1, 2).reshape(b, n, dim))
            x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
        logits = lm.linear(lm.out_norm(x[:, -1:]))[:, 0]
        return logits, torch.stack(ks), torch.stack(vs)


def check_batched(lm_path: Path, cfg, prefix: np.ndarray, card: int, tol: float | None) -> None:
    """Two rows decoded together vs. each row alone. Exact for fp32; INT8 differs slightly because
    activations are quantized with one scale per batch."""
    s = ort.InferenceSession(str(lm_path))
    empty = np.zeros((cfg.num_layers, 1, 0, cfg.num_heads, cfg.dim // cfg.num_heads), np.float32)
    rows = []
    for tok in (5, 6):
        lg, pk, pv = s.run(None, {"tokens": np.array([[card, tok]]), "prefix": prefix, "past_k": empty, "past_v": empty})
        lg2, _, _ = s.run(None, {"tokens": np.array([[7]]), "prefix": prefix[:, :0], "past_k": pk, "past_v": pv})
        rows.append((lg, lg2, pk, pv))
    pk = np.concatenate([r[2] for r in rows], 1)
    pv = np.concatenate([r[3] for r in rows], 1)
    lg2, _, _ = s.run(None, {"tokens": np.array([[7], [7]]), "prefix": np.repeat(prefix[:, :0], 2, 0), "past_k": pk, "past_v": pv})
    both = np.concatenate([r[1] for r in rows], 0)
    err = float(np.abs(lg2 - both).max())
    same = bool((lg2.argmax(-1) == both.argmax(-1)).all())
    print(f"{lm_path.name}: batched vs single rows max |diff| {err:.2e}, same top token: {same}")
    if tol is not None:
        assert err < tol, f"batched decoding differs from single rows: {err}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=["small", "medium", "large"], required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True, help="clone of github.com/muscriptor/muscriptor")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.reference))
    import muscriptor.transcription_model as tm

    cfg = tm._CONFIGS[args.size]
    lm = tm.TranscriptionModel.load_model(str(args.checkpoint), device="cpu", dtype="float32")._model.eval()
    dh = cfg.dim // cfg.num_heads

    with torch.no_grad():
        cond = Conditioner(lm).eval()
        cond_path = args.out / "cond.onnx"
        torch.onnx.export(
            cond, (torch.randn(1, SEGMENT) * 0.1, torch.tensor([[-1]]), torch.tensor([[-1]])), str(cond_path),
            opset_version=17, dynamo=False, input_names=["audio", "instrument", "dataset"], output_names=["prefix"],
            dynamic_axes={"instrument": {1: "k"}, "prefix": {1: "p"}},
        )
        prefix = cond(torch.randn(1, SEGMENT) * 0.1, torch.tensor([[4, 5, 6]]), torch.tensor([[-1]]))

        # Traced with B=2 so nothing specializes on a batch of one.
        dec = Decoder(lm, cfg.num_heads).eval()
        fp32 = args.out / "lm.onnx"
        torch.onnx.export(
            dec,
            (torch.tensor([[lm.card, 5, 6]] * 2), prefix.repeat(2, 1, 1),
             torch.randn(cfg.num_layers, 2, 4, cfg.num_heads, dh) * 0.1, torch.randn(cfg.num_layers, 2, 4, cfg.num_heads, dh) * 0.1),
            str(fp32), opset_version=17, dynamo=False,
            input_names=["tokens", "prefix", "past_k", "past_v"], output_names=["logits", "present_k", "present_v"],
            dynamic_axes={
                "tokens": {0: "b", 1: "s"}, "prefix": {0: "b", 1: "p"},
                "past_k": {1: "b", 2: "t"}, "past_v": {1: "b", 2: "t"},
                "logits": {0: "b"}, "present_k": {1: "b", 2: "t2"}, "present_v": {1: "b", 2: "t2"},
            },
        )

    # INT8 weights for every MatMul except the LM head (its width is the vocabulary size).
    m = onnx.load(str(fp32))
    inits = {i.name: i for i in m.graph.initializer}
    head = [n.name for n in m.graph.node if n.op_type == "MatMul" and any(i in inits and list(inits[i].dims)[-1] == lm.card for i in n.input)]
    int8 = args.out / "lm-int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"], nodes_to_exclude=head, per_channel=True)
    check_batched(fp32, cfg, prefix.numpy(), lm.card, 1e-3)
    check_batched(int8, cfg, prefix.numpy(), lm.card, None)
    print("exported", cond_path, int8)


if __name__ == "__main__":
    main()
