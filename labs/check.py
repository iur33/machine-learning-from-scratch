"""python -m labs.check TOPIC [--answers | --record [file]]"""
import argparse
import json
import os
import unittest
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description="运行手写模块的正确性检查")
    names = {"attention": "Attention", "lora": "LoRA", "connect": "Connect"}
    linked = ("stream", "tune", "preference", "rollout")
    others = sorted(f.stem for f in Path(__file__).with_name("unit").glob("*.py")
                    if f.stem not in {"__init__", "attention", "lora"})
    p.add_argument("topic", choices=(*names, *others, *linked, "all"), nargs="?", default="all")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--record", nargs="?", const=Path("模块自测.json"), type=Path,
                        help="成功后生成可导入的模块自测记录，同一份记录允许合并")
    output.add_argument("--answers", action="store_true", help="只验证参考答案，不能用作练习通过证明")
    args = p.parse_args()
    sections = set(others) | {"attention", "lora"}
    if args.record and args.topic not in sections | {"all"}:
        p.error("--record 只记录单节练习，联调项目请单独检查")
    os.environ["BOOK_SOLUTIONS"] = "1" if args.answers else "0"
    from labs import test_handbook
    test_handbook.torch.set_num_threads(1)
    print("检查参考答案" if args.answers else "检查手写代码", flush=True)
    suite = unittest.TestSuite()
    for key, cls in names.items():
        if args.topic in ("all", key):
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(getattr(test_handbook, cls)))
    from labs.test_course import Course
    for key in others:
        if args.topic in ("all", key):
            suite.addTest(Course("test_" + key))
    from labs.test_links import Links
    for key in linked:
        if args.topic in ("all", key):
            suite.addTest(Links("test_" + key))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.record:
        record(args.record, sections if args.topic=="all" else {args.topic}, sections)


def record(dest, added, sections):
    """只写本书的通过清单，不存主机、路径、输入、个人信息或源代码。"""
    passed = set(added)
    if dest.is_symlink():
        raise SystemExit("请换一个新文件名存放自测记录")
    mode = "x"
    if dest.exists():
        try:
            if dest.stat().st_size > 16000:
                raise ValueError()
            old = json.loads(dest.read_text(encoding="utf-8"))
            if (set(old)!={"format","passed"} or old["format"]!="handbook-lab-v1"
                or not isinstance(old["passed"],list) or not set(old["passed"])<=sections):
                raise ValueError()
            passed.update(old["passed"])
        except (TypeError,KeyError,OSError,ValueError):
            raise SystemExit("原文件不是本书的自测记录，请使用新的 --record 文件名")
        mode = "w"
    if not passed<=sections:
        raise ValueError("未知章节")
    with dest.open(mode,encoding="utf-8") as out:
        json.dump({"format":"handbook-lab-v1","passed":sorted(passed)},out)
        out.write("\n")
    print("已保存", len(passed), "节模块自测结果。可在手册的学习进度中导入。")


if __name__ == "__main__":
    main()
