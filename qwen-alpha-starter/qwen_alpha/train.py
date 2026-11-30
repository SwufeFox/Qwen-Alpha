"""Train a synthetic control, never a market strategy. All results labeled synthetic."""
from __future__ import annotations
import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from .data import CONTROL_TASKS, make_controls, classification_metrics
from .encoder import FinancialEncoder, EncoderConfig, NumericClassifier, count_parameters
from .backbone import FrozenBackboneClassifier, load_qwen, tiny_random_qwen


FEATURE_KEYS=("market","observed","alpha","alpha_observed")


def get_model(args, cfg):
    encoder=FinancialEncoder(cfg)
    if args.mode=="numeric":
        return NumericClassifier(encoder)
    if args.mode=="tiny-random-qwen":
        backbone,query=tiny_random_qwen()
    else:
        dtype=torch.bfloat16 if args.device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
        backbone,query=load_qwen(args.model,args.revision,not args.allow_download,dtype)
    return FrozenBackboneClassifier(encoder,backbone,query,args.checkpointing)


def tensor_inputs(batch, device, ablate="none"):
    out={k:torch.as_tensor(batch[k],device=device) for k in FEATURE_KEYS}
    if ablate=="market":
        out["observed"]=torch.zeros_like(out["observed"])
    elif ablate=="alpha":
        out["alpha_observed"]=torch.zeros_like(out["alpha_observed"])
    return out


def parser():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["numeric","tiny-random-qwen","qwen"],default="numeric")
    p.add_argument("--model",default="Qwen/Qwen3-0.6B")
    p.add_argument("--revision")
    p.add_argument("--allow-download",action="store_true")
    p.add_argument("--checkpointing",action="store_true")
    p.add_argument("--device",default="cpu")
    p.add_argument("--task", choices=CONTROL_TASKS, default="xor")
    p.add_argument("--ablate",choices=["none","market","alpha"],default="none")
    p.add_argument("--seed",type=int,default=11)
    p.add_argument("--data-seed", type=int, help="share train and test worlds across model seeds")
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--eval-samples",type=int,default=512)
    p.add_argument("--window",type=int,default=64)
    p.add_argument("--assets",type=int,default=32)
    p.add_argument("--features",type=int,default=8)
    p.add_argument("--patch",type=int,default=8)
    p.add_argument("--width",type=int,default=128)
    p.add_argument("--latents",type=int,default=32)
    p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--output",default="results/control.json")
    p.add_argument("--save-checkpoint",action="store_true",
                   help="save trainable encoder/projector/head only, never duplicate frozen Qwen weights")
    p.add_argument("--threads",type=int,default=2)
    return p


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data_seed = args.seed if args.data_seed is None else args.data_seed
    if min(args.steps, args.batch_size, args.eval_samples) < 1:
        raise ValueError("steps, batch size and evaluation samples must be positive")
    cfg=EncoderConfig(args.features,args.window,args.patch,args.width,4,2,args.latents,0.0)
    model=get_model(args,cfg).to(args.device)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    start=time.perf_counter()
    last_loss=None
    for step in range(args.steps):
        batch = make_controls(args.batch_size, args.window, args.assets, args.features,
                              data_seed + step, args.task)
        logits=model(**tensor_inputs(batch,args.device,args.ablate))
        loss=torch.nn.functional.cross_entropy(logits,torch.as_tensor(batch["labels"],device=args.device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
        optimizer.step()
        last_loss=float(loss.detach().cpu())
    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)
    train_seconds=time.perf_counter()-start
    model.eval()
    probabilities=[]; labels=[]
    with torch.no_grad():
        for index in range(0,args.eval_samples,args.batch_size):
            batch=make_controls(min(args.batch_size,args.eval_samples-index),args.window,args.assets,args.features,
                                10_000_000+data_seed+index,args.task)
            probabilities.extend(model(**tensor_inputs(batch,args.device,args.ablate)).softmax(-1)[:,1].cpu().tolist())
            labels.extend(batch["labels"].tolist())
    result={"scope":"synthetic fusion control; not financial performance", "args":vars(args),
            "parameters":count_parameters(model), "train_seconds":train_seconds,"final_batch_loss":last_loss,
            "test":classification_metrics(labels,probabilities),
            "environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__},
            "labels":labels,"probabilities":probabilities}
    if args.mode!="numeric":
        result["resolved_model_commit"]=getattr(model.backbone.config,"_commit_hash",None)
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    if args.save_checkpoint:
        checkpoint_path=path.with_suffix(".pt")
        state={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith("backbone.")}
        torch.save({"state_dict":state,"args":vars(args),"encoder_config":vars(cfg),
                    "resolved_model_commit":result.get("resolved_model_commit")},checkpoint_path)
        result["checkpoint_path"]=str(checkpoint_path)
    path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


def main():
    result = run(parser().parse_args())
    print(json.dumps({k:v for k,v in result.items() if k not in {"labels","probabilities"}},indent=2))


if __name__=="__main__":
    main()

