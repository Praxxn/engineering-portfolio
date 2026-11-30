"""Small, auditable SmolVLM LoRA experiment. Run on CPU or a CUDA GPU.
No benchmark claims: ChartQA may overlap the base model's pretraining.
"""
import argparse, json, random, time, hashlib, platform, re
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForImageTextToText, set_seed
from peft import LoraConfig, get_peft_model
from huggingface_hub import model_info, dataset_info

MODEL="HuggingFaceTB/SmolVLM-256M-Instruct"
DATA="HuggingFaceM4/ChartQA"
def args():
    p=argparse.ArgumentParser()
    p.add_argument("--train",type=int,default=32)
    p.add_argument("--test",type=int,default=12)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--out",default="vlm-results")
    return p.parse_args()
def main():
    a=args(); assert a.train>0 and a.test>0 and a.epochs>0
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    set_seed(42); random.seed(42); torch.set_num_threads(min(4,torch.get_num_threads()))
    device="cuda" if torch.cuda.is_available() else "cpu"
    dtype=torch.bfloat16 if device=="cuda" and torch.cuda.is_bf16_supported() else torch.float32
    model_rev=model_info(MODEL).sha; data_rev=dataset_info(DATA).sha
    processor=AutoProcessor.from_pretrained(MODEL,revision=model_rev)
    base=AutoModelForImageTextToText.from_pretrained(MODEL,revision=model_rev,torch_dtype=dtype).to(device)
    # Explicitly select language attention projections, not vision modules.
    targets=[n for n,m in base.named_modules() if isinstance(m,torch.nn.Linear) and n.endswith((".q_proj",".v_proj")) and "vision" not in n]
    if not targets: raise RuntimeError("No compatible language projections found")
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,target_modules=targets))
    model.print_trainable_parameters()
    train=list(load_dataset(DATA,revision=data_rev,split="train",streaming=True).take(a.train))
    test=list(load_dataset(DATA,revision=data_rev,split="test",streaming=True).take(a.test))
    assert len(train)==a.train and len(test)==a.test
    def prompt(row,answer=False):
        msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":row["query"]+" Answer briefly."}]}]
        if answer: msg.append({"role":"assistant","content":[{"type":"text","text":str(row["label"])}]})
        return processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=not answer)
    def pack(row,answer=False):
        image=row["image"].convert("RGB"); image.thumbnail((512,512))
        batch=processor(text=prompt(row,answer),images=[image],return_tensors="pt")
        return {k:v.to(device=device,dtype=dtype) if v.is_floating_point() else v.to(device) for k,v in batch.items()}
    def norm(s): return " ".join(str(s).strip().casefold().split()).rstrip(".")
    @torch.no_grad()
    def evaluate():
        model.eval(); records=[]
        for row in test:
            b=pack(row); ids=model.generate(**b,max_new_tokens=16,do_sample=False)
            answer=processor.batch_decode(ids[:,b["input_ids"].shape[1]:],skip_special_tokens=True)[0]
            records.append({"question":row["query"],"target":str(row["label"]),"prediction":answer,"correct":norm(answer)==norm(row["label"])})
        return {"exact_match":sum(r["correct"] for r in records)/len(records),"n":len(records),"predictions":records}
    start=time.time()
    with model.disable_adapter(): before=evaluate()
    params=[p for p in model.parameters() if p.requires_grad]
    initial=[p.detach().cpu().clone() for p in params]
    opt=torch.optim.AdamW(params,lr=1e-4)
    history=[]
    for epoch in range(a.epochs):
        model.train()
        for i in torch.randperm(len(train)).tolist():
            row=train[i]; full=pack(row,True); prefix=pack(row)
            n=prefix["input_ids"].shape[1]; ids=full["input_ids"]
            if not torch.equal(ids[:,:n],prefix["input_ids"]): raise RuntimeError("Chat template prefix differs; inspect masking before training")
            labels=ids.clone(); labels[:,:n]=-100
            if not (labels!=-100).any(): raise RuntimeError("No supervised answer tokens")
            opt.zero_grad(set_to_none=True)
            loss=model(**full,labels=labels,use_cache=False).loss
            if not torch.isfinite(loss): raise RuntimeError("Non-finite training loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
            rec={"epoch":epoch+1,"step":len(history)+1,"loss":float(loss.detach().cpu())}; history.append(rec); print(rec,flush=True)
    changed=any(not torch.equal(p.detach().cpu(),v) for p,v in zip(params,initial))
    if not changed: raise RuntimeError("LoRA weights did not change")
    after=evaluate()
    model.save_pretrained(out/"adapter",safe_serialization=True)
    processor.save_pretrained(out/"processor")
    metrics={"model":MODEL,"model_revision":model_rev,"dataset":DATA,"dataset_revision":data_rev,"seed":42,"device":device,"dtype":str(dtype),"torch":torch.__version__,"python":platform.python_version(),"train_n":len(train),"test_n":len(test),"epochs":a.epochs,"rank":8,"alpha":16,"learning_rate":1e-4,"trainable_parameters":sum(p.numel() for p in params),"changed_adapter":changed,"before":before,"after":after,"history":history,"elapsed_seconds":round(time.time()-start,2),"warning":"Tiny sample; exact match only, possible pretraining overlap. Not a production benchmark."}
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    (out/"README.md").write_text("# Executed SmolVLM LoRA smoke test\n\nAI-assisted experiment; not professional experience.\n\nBase: "+MODEL+"\n\nDataset: "+DATA+"\n\nTrain/test samples: "+str(len(train))+"/"+str(len(test))+"\n\nExact match before/after: "+str(before["exact_match"])+"/"+str(after["exact_match"])+"\n\nAdapter weights changed: "+str(changed)+"\n\nSmall sample, possible pretraining overlap; see metrics.json for individual predictions, loss history and configuration.\n")
    print(json.dumps({k:v for k,v in metrics.items() if k not in ("before","after","history")},indent=2))
if __name__=="__main__": main()
