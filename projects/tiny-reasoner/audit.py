"""核对已有实验记录，不加载模型也不开始训练。--write 可重建网页图表数据。"""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import sys
from arithmetic import audit, split, verify, WIDTH, encode, decode

HOME=Path(__file__).resolve().parent
SEEDS=(314159,271828,161803)
BRANCHES=("pre","sft","lora","dpo","grpo4","grpo8")
DIAG=("lora","lora_fast","lora_symbols","lora_symbols_fast")
KEYS=("format","trace","answer","exact","reward")


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def stream(f):
    return [json.loads(s) for s in f.read_text(encoding="utf-8").splitlines()]


def curves(folder,spec,name,diag=False):
    rows=[r for r in stream(folder/("diag-curve.jsonl" if diag else "curve.jsonl"))
          if r["stage"]==name]
    n=spec['steps']
    assert [r["step"] for r in rows]==list(range(n+1))
    assert all(math.isfinite(r["loss"]) for r in rows[1:])
    if name.startswith("grpo"):
        assert all(r["old_ratio_error"] < 1e-5 and 0 <= r["flat"] <= 1 for r in rows[1:])
    if name == "dpo":
        assert rows[-1]["pairs"] == spec["pairs"]
        for record in rows:
            if "pairs" not in record:
                continue
            m=record["pairs"]
            ref=rows[0]["pairs"]
            diff=(m["chosen"]-m["rejected"])-(ref["chosen"]-ref["rejected"])
            assert math.isclose(m["gap"], read(HOME/"settings.json")["dpo"]["beta"]*diff, abs_tol=1e-5)
    assert rows[-1]['dev']==spec['dev']
    sample=[]
    for i,r in enumerate(rows):
        if "dev" not in r:
            continue
        window=rows[max(1,i-n//10+1):i+1]
        point={"step":i,"exact":r["dev"]["exact"],"dev_ce":r["dev"]["sft_ce"],"ppl":r["dev"]["pre_ppl"]}
        if 'pairs' in r:
            point.update(r["pairs"])
        if window:
            for field in ("loss","reward","entropy","rollout_kl","length","flat","active_clip"):
                if field in r:
                    point[field]=mean(t[field] for t in window)
        sample.append({k:round(v,8) for k,v in point.items()})
    assert len(sample)==11
    return sample


def one(seed):
    folder=HOME/"evidence"/str(seed)
    main=read(folder/"report.json")
    diag=read(folder/"diag-report.json")
    for d in (main,diag):
        assert d["mode"]=="full" and d["config"]==read(HOME/"settings.json")
        assert d.get("train_seed",d["config"]["seed"])==seed
        assert d["counts"]["test"]==600
    assert diag["diagnostic"] and all("test" not in s for s in diag["stages"].values())
    assert tuple(main["stages"])==BRANCHES
    data=split(main["config"]["seed"])
    gold={p.prompt:p for p in data["test"]}
    pred=stream(folder/"predictions.jsonl")
    assert len(pred)==len(gold)==len({r["prompt"] for r in pred})
    for row in pred:
        assert row["gold"]==gold[row["prompt"]].chosen
    assert main["stages"]["pre"]["cache"]["same_tokens"]
    for row in pred:
        for key in BRANCHES:
            output=row[key]
            assert 1 <= len(output) <= WIDTH and decode(encode(output))==output
    result={"stages":{},"diagnosis":{},"cache":main["stages"]["pre"]["cache"]}
    for mode in BRANCHES:
        stats=main["stages"][mode]
        observed=[verify(gold[r["prompt"]],r[mode]) for r in pred]
        for k,vec in zip(KEYS,zip(*observed)):
            assert abs(stats["test"][k]-mean(vec))<1e-9,(mode,k)
        assert sum(s[3] for s in observed)==stats["test"]["correct"]
        assert abs(mean(len(r[mode]) for r in pred)-stats["test"]["length"])<1e-9
        want_parent=None if mode=="pre" else ("pre" if mode in ("sft","lora") else "sft")
        assert stats["parent"]==want_parent
        history=curves(folder,stats,mode)
        if stats["parent"]:
            parent=main['stages'][stats["parent"]]
            assert abs(history[0]['dev_ce']-parent["dev"]["sft_ce"])<1e-5
        changes=Counter((r["sft"]==r["gold"],r[mode]==r["gold"]) for r in pred)
        result["stages"][mode]=dict(curve=history,test=stats["test"],trainable=stats["trainable"],
            mib=stats["peak_train_mib"],seconds=stats["train_seconds"],
            gained=changes[False,True],lost=changes[True,False])
    for mode in DIAG:
        stats=diag["stages"][mode]
        assert stats["parent"]=="pre" and stats["dev"]["n"]==len(data["dev"])
        result["diagnosis"][mode]=dict(curve=curves(folder,stats,mode,True),dev=stats["dev"])
    # Include complete test predictions so the reader can inspect regressions
    # without trusting a selection made for the text.
    result["examples"]=[{k:r[k] for k in ("prompt","gold",*BRANCHES)} for r in pred]
    return result


def capacity():
    """回查较大模型的显存记录，不把短流程当成一次测试集评估。"""
    from capacity import layout
    folder=HOME/"evidence"/"capacity"
    report=read(folder/"report.json")
    curve=stream(folder/"curve.jsonl")
    shape,n,limit=layout("500m")
    assert report["mode"]=="capacity-only" and report["training_budget_gib"]==limit
    assert all(report["config"][key]==v for key,v in shape.items())
    assert report["parameters"]==n==499493120 and "test" not in report["counts"]
    assert len(curve)==18 and tuple(report["stages"])==BRANCHES
    for k,s in report["stages"].items():
        assert "test" not in s and s["batch"]==8 and s["steps"]==2
        assert s["total"]-(s["trainable"] if k=="lora" else 0)==n
        assert 0<s["peak_train_mib"]<=s["peak_with_validation_mib"]<=s["peak_reserved_mib"]<=1024*limit
        stage=[r for r in curve if r["stage"]==k]
        assert [r["step"] for r in stage]==[0,1,2] and stage[-1]["dev"]==s["dev"]
        assert all(math.isfinite(r["loss"]) and math.isfinite(r["grad"]) for r in stage[1:])
        print("capacity",k,"training peak / reserved MiB",round(s["peak_train_mib"],2),s["peak_reserved_mib"])


def main():
    if not __debug__:
        raise RuntimeError("请关闭 -O，以启用检查")
    audit()
    capacity()
    table=[dict(seed=s,**one(s)) for s in SEEDS]
    for kind in BRANCHES:
        stats=[r["stages"][kind] for r in table]
        scores=[r["test"]["correct"] for r in stats]
        print(kind, scores, f"{mean(scores)/6:.2f}%", "versus SFT",
              [(x["gained"],x["lost"]) for x in stats])
    for kind in DIAG:
        nums=[r["diagnosis"][kind]["dev"]["correct"] for r in table]
        print("diagnosis",kind,nums,f"{mean(nums)/2.5:.2f}%")
    dest=HOME/"figures.json"
    if "--write" in sys.argv:
        dest.write_text(json.dumps(table,separators=(",",":"),allow_nan=False)+"\n",encoding="utf-8")
    assert read(dest)==table
    print("Checked 3 seeds, 18 held-out prediction sets and 12 development-only comparisons.")


if __name__=="__main__":
    main()
