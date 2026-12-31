"""短流程测量同一个解码器在更大宽度下的资源占用。仅验证可执行性，不看测试集。"""
import argparse
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
SHAPES = {
    # width, heads, hidden, layers, allocator limit GiB
    "500m": (1280, 20, 3712, 24, 14),
    "1500m": (2048, 32, 5504, 30, 40),
}
GIB = 2**30


def layout(name):
    d, h, f, n, limit = SHAPES[name]
    # 两张词表，输出 RMSNorm。每层含四个投影、三张前馈矩阵和两次 RMSNorm。
    count = 2*18*d + d + n*(4*d*d + 3*d*f + 2*d)
    return dict(width=d, heads=h, hidden=f, layers=n), count, limit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=SHAPES, default="500m")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=["cuda"])
    p.add_argument("--guard-gpu")
    p.add_argument("--wall-limit", type=int, default=600)
    args = p.parse_args()
    shape, expected, limit = layout(args.size)
    print(args.size, shape, "parameters", expected, "allocator limit (GiB)", limit)
    print("FP32 weights, gradients and two AdamW moments (GiB):",round(16*expected/GIB,3))
    if not args.out and not args.device:
        print("Estimate only. No model allocated.")
        return
    if not args.out or not args.device:
        p.error("实测需要同时指定 --out 新目录与 --device cuda")
    if args.out.exists():
        p.error("请换一个新的结果目录")
    parent = next(a for a in args.out.resolve().parents if a.exists())
    if shutil.disk_usage(parent).free < 12*expected + GIB:
        p.error("请预留至少三份 FP32 参数的磁盘空间")
    from train import Run, torch, save, audit
    # 复用训练循环。diagnose=True 让 Run.stage 仅走验证集，下面显式指定各分支。
    args.config = HERE / "settings.json"
    args.diagnose = True
    args.keep = args.smoke = False
    args.train_seed = None

    class Probe(Run):
        def evaluate(self, net, subset, stage):
            if subset != "dev":
                raise RuntimeError("资源测量禁止评估测试集")
            self.capture()
            record = super().evaluate(net, subset, stage)
            self.capture()
            return record

        def capture(self):
            pair = (torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved())
            self.high = [max(prior, current) for prior,current in zip(self.high,pair)]

        def measure(self, name, parent=None, group=None):
            self.high = [0, 0]
            self.stage(name, parent, group)
            self.capture()
            row = self.results[name]
            row["peak_with_validation_mib"] = self.high[0] / 2**20
            row["peak_reserved_mib"] = self.high[1] / 2**20
            assert row["trainable"] > 0 and "test" not in row
            assert self.high[0] <= self.high[1] <= limit*GIB
            assert row["total"] - (row["trainable"] if name=="lora" else 0)==expected
            save(self.out/"report.json", self.info)

    audit()
    run = Probe(args)
    total = torch.cuda.get_device_properties(0).total_memory
    if total <= limit*GIB:
        raise RuntimeError("当前设备不足以进行该档位测量。请改用小模型或只看理论估算。")
    torch.cuda.set_per_process_memory_fraction(limit*GIB/total)
    run.data = {k:v[:8] for k,v in run.data.items() if k!="test"}
    run.cfg.update(shape)
    for key in ("pre", "sft", "dpo", "group"):
        run.cfg[key].update(bs=8, steps=2, warm=1)
    run.info.update(mode="capacity-only", training_budget_gib=limit, parameters=expected,
                    counts={k:len(v) for k,v in run.data.items()})
    save(run.out/"setup.json", run.info)
    for stage,parent,g in [("pre",None,None),("sft","pre",None),("lora","pre",None),
                           ("dpo","sft",None),("grpo4","sft",4),("grpo8","sft",8)]:
        run.measure(stage,parent,g)
    for name in ("pre","sft"):
        (run.out/(name+".pt")).unlink()
    print("CAPACITY OK",expected, "parameters. No test set used.")


if __name__=="__main__":
    main()
