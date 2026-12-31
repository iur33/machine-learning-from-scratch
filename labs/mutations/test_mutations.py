"""只在内存里修改参考实现。导入错误、运行崩溃都不能当作通过。"""
from pathlib import Path
import os
import unittest
from types import ModuleType
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from unittest.mock import patch

from labs import test_handbook as tests
from labs import test_course, test_links, check
from labs.solutions import attention, lora, connect

ROOT = Path(__file__).resolve().parents[1] / "solutions"
EDITS = [
    ("attention", "dim=-1", "dim=-2", "归一化轴反了"),
    ("attention", "/ math.sqrt(q.size(-1))", "", "少了点积缩放"),
    ("attention", "return p @ v, p", "return p @ v, torch.eye(p.size(-1), dtype=p.dtype).expand_as(p)", "权重偷换成单位阵"),
    ("attention", "if causal:", "if False:", "漏掉因果掩码"),
    ("attention", "q, k, v =", "k, q, v =", "查询和键交换"),
    ("lora", "alpha / rank", "1.0", "漏乘缩放系数"),
    ("lora", "self.B @ self.A", "self.B @ self.A * 2", "合并重复计入增量"),
    ("lora", "self.base(x) +", "self.base(x).detach() +", "误切输入梯度"),
    ("lora", "base.requires_grad_(False)", "base", "漏冻基座"),
    ("connect", "new.v = adapter_type(new.v, rank, alpha)", "new.v = new.v", "漏装 V 分支"),
    ("connect", 'in ("q", "v")', 'in ("q",)', "只合并 Q 分支"),
]


# 每个小节至少一种容易写出、形状却仍能对上的错误。
CASES = [
    ("axes", "flat_g.sum(0)", "flat_g.mean(0)", "重复取偏置梯度均值"),
    ("prob", "(k+a-1)/(n+a+b-2)", "(k+a)/(n+a+b)", "混淆众数和均值"),
    ("softmax", "len(y)*temperature", "len(y)", "遗漏温度的链式法则"),
    ("kl", "cross-h", "h-cross", "散度符号颠倒"),
    ("metric", ".5*(diff==0)", "1.*(diff==0)", "并列得满分"),
    ("trees", "y-z.sigmoid()", "z.sigmoid()-y", "伪残差方向错误"),
    ("activations", "2 * (s - 1)", "1 * (s - 1)", "XOR 忘记抵消重合区"),
    ("bp", "db.append(delta.sum(0))", "db.append(delta.mean(0))", "BP 对批量重复求均值"),
    ("adam", "(1-lr*decay)*w", "w", "忘记解耦衰减"),
    ("schedule", "keep_mask / (1-p)", "keep_mask", "丢弃后漏缩放"),
    ("norm", "var.detach()*n/(n-1)", "var.detach()", "运行方差未修正"),
    ("norm", "gain*x*torch.rsqrt", "gain*(x-x.mean(-1,keepdim=True))*torch.rsqrt", "RMSNorm 额外减均值"),
    ("mlp", "deepcopy(model.state_dict())", "model.state_dict()", "早停快照随训练改变"),
    ("cnn", "return g+(g*", "return (g*", "丢掉残差短路梯度"),
    ("rnn", "grad[:,t]+future", "grad[:,t]", "不传递未来时刻梯度"),
    ("gates", "z*h+(1-z)*n", "z*n+(1-z)*h", "把 GRU 更新门用反"),
    ("heads", "x.transpose(1, 2).reshape", "x.reshape", "直接展平不同的头"),
    ("mask", "pos[-nq:, None]", "pos[:nq, None]", "从左上角对齐增量掩码"),
    ("rope", "pos[:, None].to(dtype)", "(pos[:, None]-offset).to(dtype)", "每块位置重置为零"),
    ("block", "mid = x + self.o", "mid = self.o", "解码块省略残差"),
    ("flash", "num * scale + exp", "num + exp", "累计分子未换基准"),
    ("tokenizer", "vocab[a]+vocab[b]", "vocab[b]+vocab[a]", "字节拼接顺序反了"),
    ("gpt", "sum(sums)/n", "sum(sums)/len(sums)", "按批次数换算困惑度"),
    ("decode", "indices // score.size(1)", "indices % score.size(1)", "束搜索中父节点解析错误"),
    ("cache", "rotary(q, n)", "rotary(q, 0)", "新查询忽略历史长度"),
    ("minigpt", "self.readout(self.final(x))", "self.readout(x)", "省略最终归一化"),
    ("moe", "gather(1,ids).softmax(-1)", "softmax(-1).gather(1,ids)", "路由截断后未重新归一"),
    ("sft", "target[:, 1:] &", "target[:, :-1] &", "标签和目标掩码错位"),
    ("sft", " & valid[:, :-1]", "", "首词用填充预测"),
    ("amp", "(means * counts).sum() / counts.sum()", "means.mean()", "微批次等权而未按词加权"),
    ("quant", "i[::2] | (i[1::2] << 4)", "i[1::2] | (i[::2] << 4)", "半字节顺序相反"),
    ("memory", "2 * batch * layers", "batch * layers", "缓存只算键不算值"),
    ("mdp", "values[::-1]", "values", "回报时间顺序颠倒"),
    ("bellman", "eye - gamma * trans", "eye + gamma * trans", "续值符号出错"),
    ("td", "v.masked_fill(done, 0.)", "v", "终止后仍自举"),
    ("pg", "(returns - baseline).detach()", "(returns - baseline)", "策略损失更新基线"),
    ("gae", "cut = terminated | truncated", "cut = terminated", "优势跨越截断边界"),
    ("ppo", "torch.minimum(raw, limited)", "torch.maximum(raw, limited)", "裁剪取了乐观侧"),
    ("ppo", "old.detach()[valid]", "old[valid]", "旧策略参与求导"),
    ("rlhf", "chosen - rejected", "rejected - chosen", "奖励标签反转"),
    ("dpo", "policy - reference.detach()", "policy - reference", "参照模型误更新"),
    ("grpo", "a.mean(1, keepdim=True)", "a.mean()", "把所有提示放进一组"),
    ("grpo", "diff.square().mean(1, keepdim=True).sqrt()", "a.std(1, keepdim=True)", "错用样本标准差"),
    ("stability", "(rows / lengths).mean()", "rows.sum() / lengths.sum()", "不同长度回答错用全局平均"),
    ("evaluation", "-c/(n-i)", "-c/n", "把无放回抽样当有放回"),
    ("design", "trace*answer", "answer", "步骤错误也算严格通过"),
    ("ablation", "both-a-b+base", "both-a-b", "交互效应少加基线"),
    ("alignment", "(change<0).all(1)", "(change<0).any(1)", "单侧下降误判为双降"),
    ("debug", "ends.cumsum(1)-ends", "ends.cumsum(1)", "结束标记也被屏蔽"),
    ("interview", "n*chance", "chance", "未计算整个组的期望数"),
    ("stream", "outputs.append(join_heads(heads)@wo)", "outputs.append(join_heads(heads)@wo*0.5)", "拼头后多缩放"),
    ("tune", "return tuned.readout(tuned.final(x))*active", "return tuned.readout(x)*active", "联调时漏掉输出归一化"),
    ("preference", "return score.reshape(b,2)", "return score.reshape(b,2).flip(1)", "调换正负例"),
    ("rollout", "pold=actions(old.detach(),ids)", "pold=actions(reference.detach(),ids)", "混淆旧策略与参考策略"),
]


def suite_for(cls):
    return unittest.defaultTestLoader.loadTestsFromTestCase(cls)


class MutationChecks(unittest.TestCase):
    @patch.dict(os.environ, BOOK_SOLUTIONS="1")
    def test_course_mutations(self):
        for name, old, new, label in CASES:
            with self.subTest(label=label):
                linked = hasattr(test_links.Links, "test_"+name)
                cls = test_links.Links if linked else test_course.Course
                owner, fn = (test_links, "project") if linked else (test_course, "api")
                case = "test_"+name
                baseline = unittest.TestResult()
                cls(case).run(baseline)
                self.assertTrue(baseline.wasSuccessful(), baseline.errors + baseline.failures)
                src = (ROOT / (name + ".py")).read_text(encoding="utf-8")
                self.assertEqual(src.count(old), 1, label + " 的替换点已变化")
                module = ModuleType("labs.solutions."+name)
                module.__package__ = "labs.solutions"
                exec(compile(src.replace(old,new),name+"_mutant.py","exec"),module.__dict__)
                original = getattr(owner, fn)
                with patch.object(owner, fn, lambda x: module if x==name else original(x)):
                    result = unittest.TestResult()
                    cls(case).run(result)
                self.assertFalse(result.errors, result.errors)
                self.assertTrue(result.failures, label + " 未被检测")
                print("检测到", label, "→", case)

    def test_report(self):
        sections = {"attention", "lora", "sft"}
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            out = Path(tmp) / "result.json"
            check.record(out, {"lora"}, sections)
            check.record(out, {"attention", "lora"}, sections)
            self.assertEqual(check.json.loads(out.read_text(encoding="utf-8")),
                             {"format":"handbook-lab-v1","passed":["attention","lora"]})
            for value in ('{"format":"handbook-lab-v1","passed":["all"]}', "个人笔记", "[]"):
                out.write_text(value, encoding="utf-8")
                with self.assertRaises(SystemExit):
                    check.record(out, {"sft"}, sections)
                self.assertEqual(out.read_text(encoding="utf-8"), value)

    def test_wrong_implementations(self):
        good = dict(SelfAttention=attention.SelfAttention, LoRALinear=lora.LoRALinear,
                    adapt=connect.adapt, merged_copy=connect.merged_copy)
        classes = dict(attention=tests.Attention, lora=tests.LoRA, connect=tests.Connect)
        with patch.multiple(tests, **good):
            for cls in classes.values():
                result = unittest.TestResult()
                suite_for(cls).run(result)
                self.assertTrue(result.wasSuccessful(), result.errors + result.failures)
        for name, old, new, label in EDITS:
            with self.subTest(label=label):
                src = (ROOT / (name + ".py")).read_text(encoding="utf-8")
                self.assertEqual(src.count(old), 1, label + " 的替换点已变化")
                scope = {}
                exec(compile(src.replace(old, new), name + "_mutant.py", "exec"), scope)
                changed = {k: scope.get(k,v) for k,v in good.items()}
                result = unittest.TestResult()
                with patch.multiple(tests, **changed):
                    suite_for(classes[name]).run(result)
                self.assertFalse(result.errors, result.errors)
                self.assertTrue(result.failures, label + " 未被检测")
                print("检测到", label, "→", result.failures[0][0].id().split(".")[-1])


if __name__ == "__main__":
    tests.torch.set_num_threads(1)
    unittest.main()
