#!/usr/bin/env python3
"""Export MuScriptor to SmeggingTrack's ONNX layout, with a batch dimension in the decoder.

  cond.onnx      audio f32[1,80000] (5 s, 16 kHz) + instrument i64[1,K] + dataset i64[1,1]
                 -> prefix f32[1, 501+1+K, dim]   (log-mel front end inside the graph)
  lm-int8.onnx   tokens i64[B,S] + prefix f32[B,P,dim] + past_k/past_v f32[L,B,T,H,64]
                 -> logits f32[B,card] (last position) + present_k/present_v f32[L,B,T+P+S,H,64]
                 B rows decode together (beams, CFG); all rows share T. INT8 weights, LM head fp32.

GPU decoder (fixed shapes, so graph compilers such as MIGraphX compile once; fp16, LM head fp32,
one shared weight file lm-gpu.weights; the KV cache always holds TMAX positions):

  lm-gpu-prefill.onnx  tokens i64[B,N] + embeds f32[B,N,dim] + n_embed i64[1] + last i64[1] + expand i64[R]
                       -> logits f32[B,card] (at position `last`) + present_k/present_v f16[L,R,TMAX,H,64]
                       Positions < n_embed take `embeds` (the prefix), the rest `tokens`; cache rows
                       are the B input rows picked by `expand` (beam copies, CFG branches).
  lm-gpu-step.onnx     tokens i64[R,1] + src i64[R] + pos i64[1] + past_k/past_v f16[L,R,TMAX,H,64]
                       -> logits f32[R,card] + present_k/present_v (row r continues past row src[r],
                       its new entry written at `pos`)

Follows the upstream model code (github.com/muscriptor/muscriptor, MIT). Run from a venv with
torch, onnx, onnxruntime, numpy, einops, safetensors, mido, soundfile, packaging, huggingface_hub:

  python muscriptor_export.py --size small --checkpoint model.safetensors --reference <clone> --out <dir>
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import onnx
import onnx.external_data_helper
import onnx.numpy_helper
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
# GPU decoder: cache positions (prefix 502+K, then at most 2000 prompt + generated tokens) and the
# prefill length (prefix + forced prompt, padded).
TMAX = 2560
NPRE = 1024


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


class GpuBlocks(nn.Module):
    """Decoder layers over a fixed-length cache, shared by the prefill and step graphs. Run in the
    model's dtype (fp16 for the export); positions, softmax and the LM head stay fp32."""

    def __init__(self, lm, heads: int):
        super().__init__()
        self.lm = lm
        self.heads = heads

    @property
    def dtype(self):
        return next(self.lm.transformer.parameters()).dtype

    def add_positions(self, x, pos):
        n, dim = x.shape[1], x.shape[2]
        half = dim // 2
        p = (torch.arange(n) + pos).view(1, -1, 1).float()
        adim = torch.arange(half, dtype=torch.float32).view(1, 1, -1)
        phase = p / (10000.0 ** (adim / (half - 1)))
        return x + torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1).to(x.dtype)

    def qkv(self, layer, x):
        """q, k, v of x, each [B,n,h,dh]."""
        b, n, dim = x.shape[0], x.shape[1], x.shape[2]
        qkv = F.linear(layer.norm1(x), layer.self_attn.in_proj_weight).reshape(b, n, 3, self.heads, dim // self.heads)
        return qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    def attend(self, layer, x, q, k_all, v_all, blocked):
        """Rest of the layer: q [B,n,h,dh], k_all/v_all [B,T,h,dh], blocked [n,T]."""
        b, n, dim = x.shape[0], x.shape[1], x.shape[2]
        dh = dim // self.heads
        scores = torch.matmul(q.transpose(1, 2), k_all.permute(0, 2, 3, 1)).float() / math.sqrt(dh)
        scores = scores.masked_fill(blocked, float("-inf"))
        out = torch.matmul(torch.softmax(scores, dim=-1).to(x.dtype), v_all.transpose(1, 2))
        x = x + layer.self_attn.out_proj(out.transpose(1, 2).reshape(b, n, dim))
        return x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))

    def head(self, x):
        return self.lm.linear(self.lm.out_norm(x.float()))


class GpuPrefill(nn.Module):
    """Prefix + forced prompt from position 0, padded to `npre`; the cache is padded to `tmax`.
    Both lengths are constants: ONNX Runtime's MIGraphX provider only takes Pad and similar
    nodes whose sizes are constant in the graph as exported."""

    def __init__(self, blocks: GpuBlocks, tmax: int, npre: int):
        super().__init__()
        self.blocks = blocks
        self.tmax = tmax
        self.npre = npre

    def to_cache(self, t):
        """[B,npre,h,dh] -> [B,tmax,h,dh], zeros after npre. A constant zero block broadcast to
        the batch: F.pad exports its sizes as runtime values, which the provider rejects."""
        b, n, h, dh = t.shape
        zeros = torch.zeros(1, self.tmax - self.npre, h, dh, dtype=t.dtype) + t[:, :1] * 0
        return torch.cat([t, zeros], dim=1)

    def forward(self, tokens, embeds, n_embed, last, expand):
        blk = self.blocks
        n = self.npre
        is_embed = (torch.arange(n) < n_embed).view(1, -1, 1)
        x = torch.where(is_embed, embeds.float(), blk.lm.emb(tokens).float()).to(blk.dtype)
        x = blk.add_positions(x, 0)
        blocked = torch.arange(n).view(1, -1) > torch.arange(n).view(-1, 1)
        ks, vs = [], []
        for layer in blk.lm.transformer.layers:
            q, k, v = blk.qkv(layer, x)
            x = blk.attend(layer, x, q, k, v, blocked)
            ks.append(self.to_cache(k).index_select(0, expand))
            vs.append(self.to_cache(v).index_select(0, expand))
        logits = blk.head(x.index_select(1, last))[:, 0]
        return logits, torch.stack(ks), torch.stack(vs)


class GpuStep(nn.Module):
    """One token per row; row r continues cache row src[r], its new entry written at `pos`."""

    def __init__(self, blocks: GpuBlocks):
        super().__init__()
        self.blocks = blocks

    def forward(self, tokens, src, pos, past_k, past_v):
        blk = self.blocks
        x = blk.add_positions(blk.lm.emb(tokens).to(blk.dtype), pos)
        kpos = torch.arange(past_k.shape[2])
        blocked = (kpos > pos).view(1, -1)
        here = (kpos == pos).view(1, -1, 1, 1)
        ks, vs = [], []
        for i, layer in enumerate(blk.lm.transformer.layers):
            q, k, v = blk.qkv(layer, x)
            k_all = torch.where(here, k, past_k[i].index_select(0, src))
            v_all = torch.where(here, v, past_v[i].index_select(0, src))
            ks.append(k_all)
            vs.append(v_all)
            x = blk.attend(layer, x, q, k_all, v_all, blocked)
        return blk.head(x)[:, 0], torch.stack(ks), torch.stack(vs)


def check_gpu_decoder(dec: Decoder, prefill: GpuPrefill, step: GpuStep, cfg, prefix: torch.Tensor, card: int, tol: float | None, label: str) -> None:
    """Greedy decode a few tokens with the reference decoder and with the GPU graphs' modules
    (in torch), from the same prompt; compares logits and the chosen tokens."""
    dh = cfg.dim // cfg.num_heads
    prompt = torch.tensor([[card, 5, 6]])
    p = prefix.shape[1]
    empty = torch.zeros(cfg.num_layers, 1, 0, cfg.num_heads, dh)
    lg, pk, pv = dec(prompt, prefix, empty, empty)
    # Prefill: prefix rows, then the prompt, padded to NPRE.
    n = p + prompt.shape[1]
    tokens = torch.zeros(1, NPRE, dtype=torch.long)
    tokens[0, p:n] = prompt[0]
    embeds = torch.zeros(1, NPRE, cfg.dim)
    embeds[0, :p] = prefix[0]
    g_lg, gk, gv = prefill(tokens, embeds, torch.tensor([p]), torch.tensor([n - 1]), torch.tensor([0, 0]))
    errs, same = [float((g_lg[0] - lg[0]).abs().max())], [bool(g_lg[0].argmax() == lg[0].argmax())]
    pos = n
    tok = int(lg[0].argmax())
    for _ in range(8):
        lg, pk, pv = dec(torch.tensor([[tok]]), prefix[:, :0], pk, pv)
        g_lg, gk, gv = step(torch.tensor([[tok], [tok]]), torch.tensor([0, 1]), torch.tensor([pos]), gk, gv)
        errs.append(float((g_lg[0] - lg[0]).abs().max()))
        same.append(bool(g_lg[0].argmax() == lg[0].argmax()) and bool((g_lg[0] - g_lg[1]).abs().max() == 0))
        tok = int(lg[0].argmax())
        pos += 1
    print(f"GPU decoder ({label}): max |logit diff| {max(errs):.2e}, same top tokens: {all(same)}")
    if tol is not None:
        assert max(errs) < tol and all(same), f"GPU decoder differs from the reference: {errs} {same}"


def share_weights(paths: list[Path], weights: Path) -> None:
    """Rewrite the graphs so identical initializers live once in `weights` (4 KiB aligned)."""
    models = [onnx.load(str(p)) for p in paths]
    offsets: dict[str, tuple[int, int]] = {}
    with open(weights, "wb") as f:
        for m in models:
            for t in m.graph.initializer:
                raw = onnx.numpy_helper.to_array(t).tobytes()
                if len(raw) < 4096:
                    continue
                key = hashlib.sha256(raw).hexdigest() + str(t.data_type) + str(list(t.dims))
                if key not in offsets:
                    at = f.tell()
                    f.write(raw)
                    f.write(b"\0" * (-f.tell() % 4096))
                    offsets[key] = (at, len(raw))
                at, n = offsets[key]
                # set_external_data wants the bytes in raw_data; they go once it has pointed there.
                for field in ("float_data", "int32_data", "int64_data", "double_data"):
                    t.ClearField(field)
                t.raw_data = raw
                onnx.external_data_helper.set_external_data(t, weights.name, offset=at, length=n)
                t.ClearField("raw_data")
                t.data_location = onnx.TensorProto.EXTERNAL
    for m, p in zip(models, paths):
        for old in p.parent.glob(p.name + "*.data"):
            old.unlink()
        onnx.save(m, str(p))


def export_gpu(lm, cfg, prefix: torch.Tensor, out: Path) -> list[Path]:
    """lm-gpu-prefill.onnx and lm-gpu-step.onnx (fp16) sharing lm-gpu.weights."""
    dh = cfg.dim // cfg.num_heads
    ref = Decoder(lm, cfg.num_heads).eval()
    gpu = copy.deepcopy(lm)
    blocks = GpuBlocks(gpu, cfg.num_heads).eval()
    prefill, step = GpuPrefill(blocks, TMAX, NPRE).eval(), GpuStep(blocks).eval()
    check_gpu_decoder(ref, prefill, step, cfg, prefix, lm.card, 1e-3, "fp32")
    gpu.half()
    gpu.out_norm.float()
    gpu.linear.float()
    check_gpu_decoder(ref, prefill, step, cfg, prefix, lm.card, None, "fp16")

    tmp = out / "gpu-tmp"
    tmp.mkdir(exist_ok=True)
    paths = [tmp / "lm-gpu-prefill.onnx", tmp / "lm-gpu-step.onnx"]
    p = prefix.shape[1]
    tokens = torch.zeros(2, NPRE, dtype=torch.long)
    embeds = prefix.new_zeros(2, NPRE, cfg.dim)
    embeds[:, :p] = prefix[0]
    torch.onnx.export(
        prefill, (tokens, embeds, torch.tensor([p]), torch.tensor([p + 2]), torch.tensor([0, 1, 1])),
        str(paths[0]), opset_version=17, dynamo=False,
        input_names=["tokens", "embeds", "n_embed", "last", "expand"], output_names=["logits", "present_k", "present_v"],
        dynamic_axes={"tokens": {0: "b"}, "embeds": {0: "b"}, "expand": {0: "r"}, "logits": {0: "b"},
                      "present_k": {1: "r"}, "present_v": {1: "r"}},
    )
    past = torch.randn(cfg.num_layers, 3, TMAX, cfg.num_heads, dh).half() * 0.1
    torch.onnx.export(
        step, (torch.tensor([[5], [6], [7]]), torch.tensor([0, 0, 2]), torch.tensor([600]), past, past.clone()),
        str(paths[1]), opset_version=17, dynamo=False,
        input_names=["tokens", "src", "pos", "past_k", "past_v"], output_names=["logits", "present_k", "present_v"],
        dynamic_axes={"tokens": {0: "r"}, "src": {0: "r"}, "past_k": {1: "r"}, "past_v": {1: "r"}, "logits": {0: "r"},
                      "present_k": {1: "r"}, "present_v": {1: "r"}},
    )
    finals = [out / q.name for q in paths]
    for q, final in zip(paths, finals):
        m = onnx.load(str(q))
        onnx.helper.set_model_props(m, {"tmax": str(TMAX), "npre": str(NPRE)})
        onnx.save(m, str(final), save_as_external_data=True, all_tensors_to_one_file=True, location=final.name + ".data")
    share_weights(finals, out / "lm-gpu.weights")
    for q in tmp.iterdir():
        q.unlink()
    tmp.rmdir()
    return finals + [out / "lm-gpu.weights"]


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
    ap.add_argument("--gpu-only", action="store_true", help="only the GPU decoder (lm-gpu-*), e.g. to re-export it")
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
        if args.gpu_only:
            gpu = export_gpu(lm, cfg, prefix, args.out)
            print("exported", *gpu)
            return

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
    with torch.no_grad():
        gpu = export_gpu(lm, cfg, prefix, args.out)
    print("exported", cond_path, int8, *gpu)


if __name__ == "__main__":
    main()
