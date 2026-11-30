"""Frozen Qwen readout. No model download at import. No language-generation claim."""
from __future__ import annotations
import torch
from torch import nn


class FrozenBackboneClassifier(nn.Module):
    """Read the last text token after a prefix of financial embeddings.

    The backbone is frozen, but autograd MUST pass through it to the projector.
    Read the bare model's hidden state to avoid B*L*vocab logits.
    """
    def __init__(self, encoder, backbone, query_ids, gradient_checkpointing=False, *, output_size=2):
        super().__init__()
        self.encoder, self.backbone = encoder, backbone
        self.backbone.requires_grad_(False)
        self.backbone.config.use_cache = False
        d = backbone.config.hidden_size
        self.projector = nn.Sequential(nn.Linear(encoder.cfg.width,d), nn.GELU(), nn.Linear(d,d))
        self.head = nn.Linear(d, output_size)
        self.register_buffer("query_ids", query_ids.long().reshape(1,-1))
        self.checkpointing = bool(gradient_checkpointing)
        if self.checkpointing:
            self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        self.train(True)

    def train(self, mode=True):
        super().train(mode)
        # Checkpointing in HF activates only in train mode. Qwen3 has zero
        # attention dropout in its published config; record any config changes.
        self.backbone.train(mode if self.checkpointing else False)
        return self

    def forward(self, **inputs):
        financial = self.projector(self.encoder(**inputs))
        embedding = self.backbone.get_input_embeddings()
        dtype = embedding.weight.dtype
        text = embedding(self.query_ids.expand(financial.size(0),-1))
        x = torch.cat((financial.to(dtype),text),dim=1)
        attention_mask = torch.ones(x.shape[:2],dtype=torch.long,device=x.device)
        position_ids = attention_mask.cumsum(-1)-1
        out = self.backbone(inputs_embeds=x,attention_mask=attention_mask,
                            position_ids=position_ids,use_cache=False,return_dict=True)
        return self.head(out.last_hidden_state[:,-1].to(self.head.weight.dtype))


CLASSIFICATION_QUERY = "Given the two observed numeric views, classify the requested target. Answer:"
RANKIC_QUERY = "Predict the candidate signal's future five-day cross-sectional RankIC."


def qwen_options(model_name, revision, local_files_only):
    from pathlib import Path
    if not Path(model_name).exists() and (revision is None or len(revision)!=40):
        raise ValueError("Remote model requires a pinned 40-character commit SHA via --revision")
    return dict(revision=revision, local_files_only=local_files_only, trust_remote_code=False)


def load_qwen(model_name, revision=None, local_files_only=True, dtype=torch.float32, *,
              random_init=False, prompt=CLASSIFICATION_QUERY):
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    kwargs = qwen_options(model_name, revision, local_files_only)
    # Load both variants under the same RNG scope. The caller's trainable encoder,
    # projector and head start from the same distribution and seed in both arms.
    with torch.random.fork_rng(devices=[]):
        tokenizer = AutoTokenizer.from_pretrained(model_name, **kwargs)
        if random_init:
            config = AutoConfig.from_pretrained(model_name, **kwargs)
            backbone = AutoModel.from_config(config, torch_dtype=dtype, attn_implementation="sdpa")
        else:
            backbone = AutoModel.from_pretrained(model_name, torch_dtype=dtype,
                                                  attn_implementation="sdpa", **kwargs)
    query_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
    return backbone, query_ids


def tiny_random_qwen():
    """API/autograd test only. These random weights contain no learned language prior."""
    from transformers import Qwen3Config, Qwen3Model
    cfg = Qwen3Config(vocab_size=128,hidden_size=64,intermediate_size=128,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
        head_dim=16,max_position_embeddings=256,attention_dropout=0.0,
        use_cache=False, use_sliding_window=False, sliding_window=None)
    cfg._attn_implementation = "eager"
    return Qwen3Model(cfg), torch.tensor([[1,7,9]])

