"""Tiny Reasoner. Complete, offline PyTorch run using only the book's modules."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
import gc
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import torch
from torch.nn import functional as F
from arithmetic import VOCAB, WIDTH, EOS, split, audit, encode, decode, verify

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from labs.solutions.minigpt import MiniGPT
from labs.solutions.lora import LoRALinear
from labs.solutions.sft import response_loss, sequence_logp
from labs.solutions.dpo import dpo_loss
from labs.solutions.grpo import group_advantage, grpo_loss

CLOCK = time.monotonic
START = CLOCK()


def read_args():
    p = argparse.ArgumentParser(description="训练及比较小型算术语言模型")
    p.add_argument("--device", choices=["cpu","cuda"], required=True)
    p.add_argument("--out", type=Path, required=True, help="新建的结果目录")
    p.add_argument("--smoke", action="store_true", help="用极小规格验证程序，不能作为效果报告")
    p.add_argument("--config", type=Path, default=HERE/"settings.json")
    p.add_argument("--diagnose", action="store_true", help="仅用开发集复核 LoRA 学习率和特殊字元")
    p.add_argument("--train-seed", type=int, help="仅改变训练随机性，保留原来的题目划分")
    p.add_argument("--wall-limit", type=int, default=5400, help="进程最长运行秒数")
    p.add_argument("--guard-gpu", help="指定已隔离可用物理卡的 UUID，检测到其他计算进程即退出")
    p.add_argument("--keep", action="store_true", help="保留各分支权重")
    args = p.parse_args()
    if args.device == "cpu" and not args.smoke:
        p.error("完整示例请在获准使用的 CUDA 环境运行，CPU 仅用于 --smoke")
    return args


def save(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")


class Run:
    def __init__(self, args):
        self.args, self.out, self.dev = args, args.out, args.device
        self.gpu = args.device=="cuda"
        self.last_check = -math.inf
        self.guard()
        self.out.mkdir(parents=True,exist_ok=False)
        self.cfg = json.loads(args.config.read_text(encoding="utf-8"))
        c = self.cfg
        if args.smoke:
            c.update(width=32, layers=2, heads=4, hidden=64, rank=4, alpha=8)
            for mode in ("pre","sft","dpo","group"):
                c[mode].update(steps=2,bs=8,warm=1)
        self.seed = c["seed"] if args.train_seed is None else args.train_seed
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)
        if self.gpu and not (torch.cuda.is_available() and torch.cuda.device_count()==1):
            raise RuntimeError("请先用 CUDA_VISIBLE_DEVICES 只开放一张获准使用的空闲卡")
        self.bf16 = self.gpu and torch.cuda.is_bf16_supported()
        self.data = split(c["seed"])
        if args.smoke:
            self.data = {k:v[:8] for k,v in self.data.items()}
        self.info = dict(train_seed=self.seed,diagnostic=args.diagnose,mode="smoke" if args.smoke else "full",config=c,
                         env=dict(python=platform.python_version(),torch=torch.__version__,
                                  gpu=torch.cuda.get_device_name() if self.gpu else "CPU",
                                  cuda=torch.version.cuda,precision="FP32 + BF16 autocast" if self.bf16 else "FP32"),
                         counts={k:len(v) for k,v in self.data.items()},stages={})
        self.results = self.info["stages"]
        save(self.out/"setup.json",self.info)
        print("SETUP",json.dumps(self.info),flush=True)

    def guard(self):
        now=CLOCK()
        if now-START >= self.args.wall_limit:
            raise TimeoutError("到达用时上限，停止训练")
        uid=self.args.guard_gpu
        if uid and now-self.last_check>4:
            if uid!=os.environ.get("CUDA_VISIBLE_DEVICES") or not uid.startswith("GPU-"):
                raise RuntimeError("物理设备与隔离配置不一致")
            text=subprocess.check_output(["nvidia-smi","-i",uid,"--query-compute-apps=pid",
                                          "--format=csv,noheader,nounits"],text=True,timeout=6)
            other=[x.strip() for x in text.splitlines() if x.strip() and x.strip()!=str(os.getpid())]
            if other:
                raise RuntimeError("检测到其他进程，停止用卡")
            self.last_check=now

    def sync(self):
        if self.gpu:
            torch.cuda.synchronize()

    def amp(self):
        return torch.autocast("cuda",dtype=torch.bfloat16) if self.bf16 else nullcontext()

    def tensor(self, rows):
        return torch.tensor(rows,device=self.dev,dtype=torch.long)

    def init(self):
        c=self.cfg
        net=MiniGPT(len(VOCAB),c["width"],c["heads"],c["hidden"],c["layers"])
        def initialize(m):
            if isinstance(m,(torch.nn.Linear,torch.nn.Embedding)):
                torch.nn.init.normal_(m.weight,std=.02)
        net.apply(initialize)
        return net.to(self.dev)

    def adapters(self,model):
        model.requires_grad_(False)
        for layer in model.blocks:
            for name in ("q","v","gate","up","down"):
                setattr(layer,name,LoRALinear(getattr(layer,name),self.cfg["rank"],self.cfg["alpha"]))
        return model

    def logits(self,net,ids):
        with self.amp():
            raw,_=net(ids)
        return raw.float()

    def scoring(self,net,tokens):
        logits=self.logits(net,tokens)
        target=torch.arange(tokens.size(1),device=self.dev)[None,:]>=WIDTH
        return sequence_logp(logits,tokens,target)

    def teacher(self,net,tokens,pre=False):
        logits=self.logits(net,tokens)
        if pre:
            return F.cross_entropy(logits[:,:-1].flatten(0,1),tokens[:,1:].flatten())
        target=(torch.arange(tokens.size(1),device=self.dev)[None,:]>=WIDTH).expand_as(tokens)
        return response_loss(logits,tokens,target,torch.ones_like(target))[0]

    @torch.no_grad()
    def generate(self,net,prompts,sample):
        ids=prompts
        past=None
        for _ in range(WIDTH):
            chunk=ids if past is None else ids[:, -1:]
            with self.amp():
                scores,past=net(chunk,past)
            z=scores[:, -1].float()
            nxt=(torch.multinomial(z.softmax(-1),1) if sample
                 else z.argmax(-1,keepdim=True))
            ids=torch.cat((ids,nxt),dim=1)
        resp=ids[:,WIDTH:]
        eos=resp.eq(EOS).long()
        mask=(eos.cumsum(-1)-eos)==0
        return ids,mask

    def action_stats(self,net,seq):
        logits=self.logits(net,seq)[:,WIDTH-1:-1]
        lp=logits.log_softmax(-1)
        token=lp.gather(2,seq[:,WIDTH:,None]).squeeze(-1)
        entropy=-(lp.detach().exp()*lp.detach()).sum(-1)
        return token,entropy

    @staticmethod
    def assess(rows,texts):
        scored=[verify(task,txt) for task,txt in zip(rows,texts)]
        keys=("format","trace","answer","exact","reward")
        means={k:sum(v)/len(scored) for k,v in zip(keys,zip(*scored))}
        means["n"]=len(rows)
        means["correct"]=sum(x[3] for x in scored)
        means["length"]=sum(map(len,texts))/len(rows)
        return means,scored

    @torch.no_grad()
    def evaluate(self,net,subset,stage):
        net.eval()
        rows=self.data[subset]
        texts=[]
        pre_loss=sft_loss=0.
        for start in range(0,len(rows),100):
            self.guard()
            chunk=rows[start:start+100]
            ids=self.tensor([encode(t.prompt) for t in chunk])
            seq,_=self.generate(net,ids,False)
            texts.extend(decode(x) for x in seq[:,WIDTH:].tolist())
            sft=self.tensor([encode(t.prompt+t.chosen) for t in chunk])
            pre=self.tensor([encode(t.pre) for t in chunk])
            sft_loss+=float(self.teacher(net,sft))*len(chunk)
            pre_loss+=float(self.teacher(net,pre,True))*len(chunk)
        values,scored=self.assess(rows,texts)
        values.update(sft_ce=sft_loss/len(rows),pre_ce=pre_loss/len(rows),
                      pre_ppl=math.exp(pre_loss/len(rows)))
        if subset=="test":
            examples=[dict(prompt=t.prompt,gold=t.chosen,prediction=txt,
                           format=s[0],trace=s[1],answer=s[2],exact=s[3],reward=s[4])
                      for t,txt,s in zip(rows,texts,scored)]
            save(self.out/(stage+"-test.json"),examples)
        net.train()
        return values

    @torch.no_grad()
    def check_cache(self, net):
        """同一批固定前缀。测得的是含 Python 开销的整个贪心循环。"""
        net.eval()
        ids=self.tensor([encode(t.prompt) for t in self.data["dev"][:32]])
        stats={}
        seqs=[]
        for use in (False,True):
            self.guard()
            net.greedy(ids,WIDTH,use)
            times=[]
            for i in range(1 if self.args.smoke else 5):
                self.sync()
                t=CLOCK()
                ids_new=net.greedy(ids,WIDTH,use)
                self.sync()
                times.append((CLOCK()-t)*1000)
            seqs.append(ids_new)
            stats["cached_ms" if use else "full_ms"]=sorted(times)[len(times)//2]
        full=net(seqs[0])[0]
        first,past=net(ids)
        rest,_=net(seqs[0][:,WIDTH:],past)
        diff=(full-torch.cat([first,rest],1)).abs().max()
        stats.update(same_tokens=torch.equal(*seqs),max_logit_diff=float(diff),batch=len(ids),
                     generated=WIDTH,precision="FP32")
        return stats

    # Keep stage-specific code close to its logged metrics.
    def examples(self,mode):
        rows=self.data["align" if mode in ("dpo","group") else mode]
        if mode=="group":
            return rows, self.tensor([encode(t.prompt) for t in rows])
        if mode=="dpo":
            return rows, self.tensor([[encode(t.prompt+s) for s in (t.chosen,t.negative(i%3))]
                                      for i,t in enumerate(rows)])
        return rows,self.tensor([encode(t.pre if mode=="pre" else t.prompt+t.chosen) for t in rows])

    @torch.no_grad()
    def dpo_readout(self,model,reference,rows):
        ids=self.tensor([[encode(t.prompt+s) for s in (t.chosen,t.negative(i%3))]
                         for i,t in enumerate(rows)]).flatten(0,1)
        a=self.scoring(model,ids).reshape(-1,2)
        b=self.scoring(reference,ids).reshape(-1,2)
        _,gap=dpo_loss(a,b,self.cfg["dpo"]["beta"])
        return dict(chosen=float(a[:,0].mean()),rejected=float(a[:,1].mean()),
                    gap=float(gap.mean()),preference=float((gap>0).float().mean()),
                    both_down=int(((a<b).all(1)&(gap>0)).sum()))

    def step(self,loss,params,opt):
        if not torch.isfinite(loss):
            raise FloatingPointError("loss 非有限")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,self.cfg["clip_grad"],error_if_nonfinite=True)
        opt.step()
        return float(norm)

    def group_step(self,model,reference,params,opt,prompts,rows,g):
        # 同题连续排列 G 条。采样与回算均不使用 Dropout，温度 1，不截断词表。
        cfg=self.cfg["group"]
        b=len(rows)
        seq,mask=self.generate(model,prompts.repeat_interleave(g,dim=0),True)
        texts=[decode(x) for x in seq[:,WIDTH:].tolist()]
        metrics,recs=self.assess([t for t in rows for _ in range(g)],texts)
        reward=torch.tensor([r[4] for r in recs],device=self.dev).reshape(b,g)
        advantage=group_advantage(reward)
        shape=(b,g,WIDTH)
        with torch.no_grad():
            old,ent=self.action_stats(model,seq)
            ref,_=self.action_stats(reference,seq)
            metrics["entropy"]=float(ent[mask].mean())
            metrics["flat"]=float((reward.max(1).values==reward.min(1).values).float().mean())
            delta=(ref-old)[mask]
            metrics["rollout_kl"]=float((delta.expm1()-delta).mean())
        for epoch in range(cfg["epochs"]):
            lp,_=self.action_stats(model,seq)
            loss,kl,clipped=grpo_loss(lp.view(shape),old.view(shape),ref.view(shape),
                                     mask.view(shape),advantage,cfg["clip"],cfg["beta"])
            if epoch==0:
                metrics["old_ratio_error"]=float((lp.detach()[mask]-old[mask]).abs().max())
            norm=self.step(loss,params,opt)
        metrics.update(loss=float(loss.detach()),grad=norm,active_clip=float(clipped),surrogate_kl=float(kl))
        return metrics

    def log(self,r):
        with (self.out/"curve.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(r,allow_nan=False)+"\n")
        if "dev" in r:
            print(r["stage"],r["step"],"ce",round(r["dev"]["sft_ce"],4),
                  "exact",r["dev"]["correct"],"/",r["dev"]["n"],
                  "elapsed",round(CLOCK()-START,1),flush=True)

    def stage(self, name, parent=None, group=None):
        gc.collect()
        if self.gpu:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        wall=CLOCK()
        mode="sft" if name.startswith("lora") else ("group" if group else name)
        settings=self.cfg[mode].copy()
        if name.endswith("_fast"):
            settings["lr"]*=10
        self.guard()
        torch.manual_seed(self.seed)
        model=self.init()
        if parent:
            model.load_state_dict(torch.load(self.out/(parent+".pt"),map_location=self.dev,weights_only=True))
        if name.startswith("lora"):
            model=self.adapters(model)
            if "_symbols" in name:
                from symbols import attach
                model=attach(model)
        reference=deepcopy(model).eval().requires_grad_(False) if mode in ("dpo","group") else None
        params=[p for p in model.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=settings["lr"],weight_decay=self.cfg["weight_decay"])
        rows,table=self.examples(mode)
        stats=dict(parent=parent,max_lr=settings["lr"],trainable=sum(p.numel() for p in params),total=sum(p.numel() for p in model.parameters()),
                   steps=settings["steps"],batches=settings["steps"]*settings.get("epochs",1),
                   batch=settings["bs"],group=group)
        rng=random.Random(self.seed+11)
        torch.manual_seed(self.seed+22)
        print("START",name,stats,flush=True)
        train_time=0.
        n,warm=settings["steps"],settings["warm"]
        max_mem=0
        for step in range(n+1):
            self.guard()
            record={"stage":name,"step":step}
            if step:
                batch=settings["bs"]//(group or 1)
                selected=[rng.randrange(len(rows)) for _ in range(batch)]
                if step<=warm:
                    rate=step/warm
                else:
                    low=self.cfg["lr_min_ratio"]
                    rate=low+(1-low)*(1+math.cos(math.pi*(step-warm)/(n-warm)))/2
                opt.param_groups[0]["lr"]=lr=rate*settings["lr"]
                self.sync()
                before=CLOCK()
                ids=table[selected]
                if mode=="group":
                    metrics=self.group_step(model,reference,params,opt,ids,[rows[i] for i in selected],group)
                else:
                    metrics={}
                    if mode=="dpo":
                        seq=ids.flatten(0,1)
                        pi=self.scoring(model,seq).reshape(-1,2)
                        with torch.no_grad():
                            ref=self.scoring(reference,seq).reshape(-1,2)
                        loss,gap=dpo_loss(pi,ref,settings["beta"])
                        metrics.update(chosen=float(pi[:,0].detach().mean()),rejected=float(pi[:,1].detach().mean()),
                                       gap=float(gap.mean()))
                    else:
                        loss=self.teacher(model,ids,mode=="pre")
                    norm=self.step(loss,params,opt)
                    metrics.update(loss=float(loss.detach()),grad=norm)
                    del loss
                self.sync()
                train_time+=CLOCK()-before
                record.update(lr=lr,**metrics)
                if self.gpu:
                    max_mem=max(max_mem,torch.cuda.max_memory_allocated())
            if step%max(1,n//10)==0 or step==n:
                record["dev"]=self.evaluate(model,"dev",name)
                if name=="dpo":
                    record["pairs"]=self.dpo_readout(model,reference,self.data["dev"])
                if self.gpu:
                    torch.cuda.reset_peak_memory_stats()
            self.log(record)
        stats.update(train_seconds=train_time,peak_train_mib=max_mem/2**20,dev=record["dev"])
        if name=="dpo":
            stats["pairs"]=record["pairs"]
        if name=="pre":
            stats["cache"]=self.check_cache(model)
        # Only the final step of every prespecified branch is evaluated on test.
        if not self.args.diagnose:
            stats["test"]=self.evaluate(model,"test",name)
        if self.args.keep or name in ("pre","sft"):
            torch.save(model.state_dict(),self.out/(name+".pt"))
        stats["wall_seconds"]=CLOCK()-wall
        self.results[name]=stats
        self.info["elapsed"]=CLOCK()-START
        save(self.out/"report.json",self.info)
        subset = "dev" if self.args.diagnose else "test"
        print("STAGE DONE",name,subset,stats[subset]["correct"],"peak",round(stats["peak_train_mib"]),flush=True)

    def run(self):
        self.stage("pre")
        if self.args.diagnose:
            for mode in ("lora","lora_fast","lora_symbols","lora_symbols_fast"):
                self.stage(mode,"pre")
            if not self.args.keep:
                (self.out/"pre.pt").unlink()
            print("DEV CHECK DONE",round(CLOCK()-START,1),flush=True)
            return
        for mode in ("sft","lora"):
            self.stage(mode,"pre")
        self.stage("dpo","sft")
        for g in self.cfg["groups"]:
            self.stage("grpo"+str(g),"sft",g)
        if not self.args.keep:
            for name in ("pre","sft"):
                (self.out/(name+".pt")).unlink()
        print("DONE",round(CLOCK()-START,1),flush=True)


if __name__=="__main__":
    args=read_args()
    audit()
    Run(args).run()
