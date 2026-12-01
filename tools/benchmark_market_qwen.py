"""Time a frozen Qwen3 readout on three prompts and synthetic market tokens."""
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch import nn

sys.path.insert(0, str(Path.cwd() / 'qwen-alpha-starter'))
from qwen_alpha.backbone import load_qwen
from qwen_alpha.rankic import _write_json

MODEL = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'
PROMPTS = ('Describe the persistence of asset ranks between the last two five-day periods.',
           'What fraction of assets gained over the most recent five days?',
           'What is the dispersion of asset returns over the most recent five days?')

torch.set_num_threads(4)
torch.manual_seed(11)
started = perf_counter()
backbone, _ = load_qwen(MODEL, REVISION, local_files_only=False, random_init=True, prompt=PROMPTS[0])
from transformers import AutoTokenizer, __version__ as transformers_version

tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True, trust_remote_code=False)
encoded = tokenizer(list(PROMPTS), padding=True, add_special_tokens=False, return_tensors='pt')
backbone.requires_grad_(False).eval()
width = backbone.config.hidden_size
projector = nn.Sequential(nn.Linear(32, width), nn.GELU(), nn.Linear(width, width))
head = nn.Linear(width, 1)
optimizer = torch.optim.AdamW([*projector.parameters(), *head.parameters()])
market = torch.randn(1, 32, 32).expand(len(PROMPTS), -1, -1)
with torch.no_grad():
    prompt_embeddings = backbone.get_input_embeddings()(encoded.input_ids)
mask = torch.cat((torch.ones(len(PROMPTS), 32, dtype=torch.long), encoded.attention_mask), dim=1)
row = torch.arange(len(PROMPTS))
last = mask.sum(dim=1) - 1
setup_seconds = perf_counter() - started


def predict():
    sequence = torch.cat((projector(market), prompt_embeddings), dim=1)
    hidden = backbone(inputs_embeds=sequence, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
    return head(hidden[row, last])


train_seconds, eval_seconds = [], []
for _ in range(3):
    start = perf_counter()
    optimizer.zero_grad(set_to_none=True)
    loss = predict().square().mean()
    loss.backward()
    optimizer.step()
    train_seconds.append(perf_counter() - start)
    start = perf_counter()
    with torch.inference_mode():
        scores = predict()
    eval_seconds.append(perf_counter() - start)
if not torch.isfinite(scores).all() or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in projector.parameters()):
    raise FloatingPointError('Invalid frozen-backbone forward or gradient')
result = {'model': MODEL, 'revision': REVISION, 'weights': 'random', 'input': 'synthetic',
          'device': 'cpu', 'dtype': 'float32', 'threads': torch.get_num_threads(),
          'torch': torch.__version__, 'transformers': transformers_version,
          'market_tokens': 32, 'prompt_lengths': encoded.attention_mask.sum(1).tolist(),
          'setup_seconds': setup_seconds, 'train_step_seconds': train_seconds, 'eval_batch_seconds': eval_seconds}
_write_json(Path(sys.argv[1]), result)
print(json.dumps(result), flush=True)
