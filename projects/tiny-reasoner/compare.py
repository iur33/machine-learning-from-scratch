"""从自己新跑的六份逐题输出复算严格正确率和配对变化。不会改动原始文件。"""
import argparse
import json
from pathlib import Path
from audit import read, BRANCHES
from arithmetic import split, verify


def compare(root):
    info = read(root / "report.json")
    if info["mode"] not in ("smoke","full") or info.get("diagnostic"):
        raise ValueError("需要完整主流程的六个分支，不接受仅验证集的记录")
    rows = split(info["config"]["seed"])["test"]
    if info["mode"]=="smoke":
        rows = rows[:8]
        print("只检查八条样本的流程，请勿用此准确率报告效果。")
    data = {q.prompt: dict(prompt=q.prompt, gold=q.chosen) for q in rows}
    for stage in BRANCHES:
        observed = read(root / (stage+"-test.json"))
        if len(observed)!=len(rows) or [r["prompt"] for r in observed]!=list(data):
            raise ValueError(stage+" 题目或顺序不一致")
        correct = 0
        for task,r in zip(rows,observed):
            pred = r["prediction"]
            exact = verify(task,pred)[3]
            if r["gold"]!=task.chosen or exact!=r["exact"]:
                raise ValueError(stage+" 判分不一致")
            correct += exact
            data[task.prompt][stage] = pred
        if correct!=info["stages"][stage]["test"]["correct"]:
            raise ValueError(stage+" 汇总计数不符")
    for stage in BRANCHES:
        baseline = [r["sft"]==r["gold"] for r in data.values()]
        hit = [r[stage]==r["gold"] for r in data.values()]
        plus = sum(not x and y for x,y in zip(baseline,hit))
        minus = sum(x and not y for x,y in zip(baseline,hit))
        print(f"{stage:>7}  {sum(hit):>3}/{len(hit)}  {sum(hit)/len(hit):7.2%}   较 SFT 改对 {plus}  改错 {minus}")
    return list(data.values())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="train.py --out 所指定的主实验目录")
    p.add_argument("--write-table", type=Path, help="可选，合成每题一行的新文件")
    args = p.parse_args()
    cases = compare(args.root)
    if args.write_table:
        with args.write_table.open("x",encoding="utf-8") as out:
            for row in cases:
                out.write(json.dumps(row,separators=(",",":"))+"\n")
