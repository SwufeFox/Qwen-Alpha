"""Measure a real forward/backward/optimizer step. No extrapolated GPU claims."""
import json
import time
from pathlib import Path
import torch
from .train import parser, get_model, tensor_inputs
from .encoder import EncoderConfig,count_parameters
from .data import make_controls


def main():
    p=parser()
    p.add_argument("--warmup",type=int,default=5)
    p.add_argument("--measure",type=int,default=20)
    args=p.parse_args()
    if args.measure < 1 or args.warmup < 1:
        raise ValueError("measure and warmup must be positive")
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
    cfg=EncoderConfig(args.features,args.window,args.patch,args.width,4,2,args.latents,0.0)
    model=get_model(args,cfg).to(args.device)
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    batch=make_controls(args.batch_size,args.window,args.assets,args.features,args.seed,args.task)
    inputs=tensor_inputs(batch,args.device,args.ablate)
    labels=torch.as_tensor(batch["labels"],device=args.device)
    def step():
        optim.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(model(**inputs),labels)
        loss.backward(); optim.step()
    cuda=args.device.startswith("cuda")
    device=torch.device(args.device)
    for _ in range(args.warmup): step()
    if cuda:
        torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
    start=time.perf_counter()
    for _ in range(args.measure): step()
    if cuda: torch.cuda.synchronize(device)
    seconds=time.perf_counter()-start
    out={"scope":"measured training steps, resident synthetic batch, excludes I/O and eval",
         "args":vars(args),"parameters":count_parameters(model),
         "seconds_per_step":seconds/args.measure,
         "samples_per_second":args.measure*args.batch_size/seconds,
         "peak_allocated_bytes":torch.cuda.max_memory_allocated(device) if cuda else None,
         "peak_reserved_bytes":torch.cuda.max_memory_reserved(device) if cuda else None,
         "device_name":torch.cuda.get_device_name(device) if cuda else "CPU",
         "torch":torch.__version__}
    if args.mode!="numeric":
        total_tokens=args.latents+model.query_ids.shape[-1]
        out["qwen_tokens_per_sample"]=total_tokens
        out["qwen_input_tokens_per_second"]=out["samples_per_second"]*total_tokens
        out["resolved_model_commit"]=getattr(model.backbone.config,"_commit_hash",None)
        out["backbone_dtype"]=str(model.backbone.get_input_embeddings().weight.dtype)
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out,indent=2))


if __name__=="__main__": main()

