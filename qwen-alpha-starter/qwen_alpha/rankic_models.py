"""Numeric, frozen-Qwen and text readouts for the same RankIC labels."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .backbone import FrozenBackboneClassifier, RANKIC_QUERY, load_qwen, qwen_options
from .encoder import EncoderConfig, FinancialEncoder
from .market import FEATURES


CHEAP_MODELS = ("mean", "ridge")
NUMERIC_MODELS = ("numeric_mlp", "numeric_transformer")
TEXT_MODELS = ("text_qwen_full", "text_qwen_summary")
QWEN_MODELS = ("random_qwen", "pretrained_qwen", "native_qwen_small", *TEXT_MODELS)
SMALL_MODELS = ("native_qwen_small", "text_qwen_full")
ALL_MODELS = (*CHEAP_MODELS, *NUMERIC_MODELS, *QWEN_MODELS)


class CandidateEncoder(nn.Module):
    def __init__(self, cfg, descriptor_size, *, broadcast=True):
        super().__init__()
        self.cfg = cfg
        self.panel = FinancialEncoder(cfg)
        self.candidate = nn.Linear(descriptor_size, cfg.width)
        self.broadcast = broadcast
        if not broadcast:
            self.candidate.requires_grad_(False)

    def forward(self, candidate, **panel):
        latent = self.panel(**panel)
        return latent + self.candidate(candidate).unsqueeze(1) if self.broadcast else latent


class NumericRegressor(nn.Module):
    def __init__(self, encoder, use_transformer):
        super().__init__()
        self.encoder = encoder
        cfg = encoder.cfg
        self.latent_attention = None
        if use_transformer:
            layer = nn.TransformerEncoderLayer(
                cfg.width, cfg.heads, 4 * cfg.width, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.latent_attention = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(cfg.width, cfg.width), nn.GELU(), nn.Linear(cfg.width, 1))

    def forward(self, **inputs):
        latent = self.encoder(**inputs)
        if self.latent_attention is not None:
            latent = self.latent_attention(latent)
        return self.head(latent.mean(dim=1))


class TextRegressor(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.requires_grad_(False).eval()
        self.head = nn.Linear(backbone.config.hidden_size, 1)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                                   use_cache=False, return_dict=True).last_hidden_state
            row = torch.arange(hidden.size(0), device=hidden.device)
            last_token = hidden[row, attention_mask.sum(dim=1) - 1]
        return self.head(last_token.to(self.head.weight.dtype))


def small_panel(config):
    text = config["text"]
    return {"small_window": text["small_window"], "small_assets": text["small_assets"],
            "decimals": text["decimals"]}


def full_text(sample, decimals):
    scale = 10 ** decimals
    market = sample["market"]
    alpha = sample["alpha"]
    signal = np.concatenate((market, alpha[..., None]), axis=-1)
    valid = np.concatenate((sample["observed"], sample["alpha_observed"][..., None]), axis=-1)
    integers = np.rint(signal.astype(np.float64) * scale).astype(np.int64)
    descriptor = np.rint(sample["candidate"].astype(np.float64) * scale).astype(np.int64)
    header = f"Channels in order per asset: {','.join(FEATURES)},alpha. Market z scores, alpha ranks. "
    header += f"Values divided by {scale}; ? missing. Oldest first, same anonymous asset order.\n"
    header += "Candidate descriptor: " + ",".join(map(str, descriptor)) + "\n"
    lines = []
    for time, (day, mask) in enumerate(zip(integers, valid), start=1 - len(market)):
        assets = (",".join(str(value) if observed else "?" for value, observed in zip(values, seen))
                  for values, seen in zip(day, mask))
        lines.append(f"{time}: " + " | ".join(assets))
    return header + "\n".join(lines) + "\n"


def summary_text(sample, factor):
    """Fixed summary at a 0.1 resolution. Token limits are checked after encoding."""
    daily = sample["market"][-1, :, 0][sample["observed"][-1, :, 0]]
    valid = sample["alpha_observed"][-1] & sample["alpha_observed"][-2]
    signal = sample["alpha"][-1, valid] - sample["alpha"][-2, valid]
    mean = str(round(10 * float(daily.mean()))) if daily.size else "?"
    spread = str(round(10 * float(daily.std()))) if daily.size else "?"
    churn = str(round(10 * float(np.abs(signal).mean()))) if signal.size else "?"
    return f"f{factor} n{daily.size} r{mean} s{spread} a{churn}\n"


class TextBatches:
    def __init__(self, inputs, view, config, model_name, tokenizer, context_limit):
        self.inputs = inputs
        self.view = view
        self.model_name = model_name
        self.query = tokenizer.encode(RANKIC_QUERY, add_special_tokens=False)
        self.tokenizer = tokenizer
        if model_name == "text_qwen_full":
            self.options = small_panel(config)
            self.limit = min(context_limit, config["text"]["max_full_tokens"])
        else:
            self.options = {}
            self.limit = min(context_limit, config["encoder"]["latents"] + len(self.query))
        self.encoded = {}

    def __call__(self, rows, device):
        missing = [int(row) for row in rows if int(row) not in self.encoded]
        if missing:
            missing = np.array(missing, dtype=int)
            panels = self.inputs.batch(missing, self.view, **self.options)
            texts = []
            for i, row in enumerate(missing):
                sample = {key: values[i] for key, values in panels.items()}
                if self.model_name == "text_qwen_full":
                    texts.append(full_text(sample, self.options["decimals"]))
                else:
                    texts.append(summary_text(sample, self.inputs.data.samples.factor[row]))
            pieces = self.tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
            for row, piece in zip(missing, pieces):
                tokens = piece + self.query
                if len(tokens) > self.limit:
                    raise ValueError(f"{self.model_name} row {row}: {len(tokens)} tokens exceeds {self.limit}; inputs were not truncated")
                self.encoded[row] = tokens
        batch = [self.encoded[row] for row in rows]
        length = max(map(len, batch))
        token_ids = np.full((len(batch), length), self.tokenizer.pad_token_id, dtype=np.int64)
        mask = np.zeros_like(token_ids)
        for row, values in enumerate(batch):
            token_ids[row, :len(values)] = values
            mask[row, :len(values)] = 1
        return {"input_ids": torch.from_numpy(token_ids).to(device),
                "attention_mask": torch.from_numpy(mask).to(device)}


def build_model(name, view, inputs, config, device):
    cfg = EncoderConfig(n_features=inputs.market.shape[-1], **config["encoder"])
    panel_options = small_panel(config) if name in SMALL_MODELS else {}
    if panel_options:
        cfg.window = panel_options["small_window"]

    def tensor_batch(rows, device):
        return {key: torch.from_numpy(values).to(device)
                for key, values in inputs.batch(rows, view, **panel_options).items()}

    if name in TEXT_MODELS:
        from transformers import AutoModel, AutoTokenizer

        qwen = config["qwen"]
        kwargs = qwen_options(qwen["model"], qwen["revision"], local_files_only=qwen.get("local_files_only", False))
        with torch.random.fork_rng(devices=[]):
            tokenizer = AutoTokenizer.from_pretrained(qwen["model"], **kwargs)
            backbone = AutoModel.from_pretrained(qwen["model"], torch_dtype=qwen_dtype(device),
                                                 attn_implementation="sdpa", **kwargs)
        batch = TextBatches(inputs, view, config, name, tokenizer, backbone.config.max_position_embeddings)
        model = TextRegressor(backbone)
        return model.to(device), batch, batch.limit
    encoder = CandidateEncoder(cfg, inputs.descriptors.shape[1],
                               broadcast=config["training"].get("candidate_broadcast", True))
    if name in NUMERIC_MODELS:
        model = NumericRegressor(encoder, use_transformer=name == "numeric_transformer")
        return model.to(device), tensor_batch, cfg.latents
    qwen = config["qwen"]
    backbone, query = load_qwen(
        qwen["model"], qwen["revision"], local_files_only=qwen.get("local_files_only", False), dtype=qwen_dtype(device),
        random_init=name == "random_qwen", prompt=RANKIC_QUERY,
    )
    model = FrozenBackboneClassifier(
        encoder, backbone, query, config["training"]["checkpointing"], output_size=1,
    )
    return model.to(device), tensor_batch, cfg.latents + query.numel()


def qwen_dtype(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float32
