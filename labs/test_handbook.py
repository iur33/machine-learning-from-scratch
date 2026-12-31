"""可用 pytest 或标准库 unittest 收集。默认检查练习文件，不加载答案。"""
import math
import os
import unittest
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

if os.environ.get("BOOK_SOLUTIONS") == "1":
    from labs.solutions.attention import SelfAttention
    from labs.solutions.lora import LoRALinear
    from labs.solutions.connect import adapt, merged_copy
else:
    from labs.unit.attention import SelfAttention
    from labs.unit.lora import LoRALinear
    from labs.mini_projects.connect import adapt, merged_copy


def close(actual, expected, what):
    torch.testing.assert_close(
        actual, expected, atol=1e-9, rtol=1e-8, msg=lambda info: what + "\n" + info
    )


def known_head(module):
    """书中可以手算的两行输入。"""
    with torch.no_grad():
        module.q.weight.copy_(torch.tensor([[0., 1.]], dtype=torch.float64))
        module.k.weight.copy_(torch.tensor([[0., math.log(3)]], dtype=torch.float64))
        module.v.weight.copy_(torch.diag(torch.tensor([2., 4.])))
    return module


def attention_oracle(net, x, causal):
    """用框架的独立实现核对输出。临时给 V 单位阵，结果就是整张权重表。"""
    q, k, v = [f(x).unsqueeze(1) for f in (net.q, net.k, net.v)]
    ref = F.scaled_dot_product_attention
    eye = torch.eye(x.size(1), dtype=x.dtype, device=x.device)
    eye = eye.expand(x.size(0), 1, -1, -1)
    return tuple(ref(q, k, val, is_causal=causal, dropout_p=0.).squeeze(1)
                 for val in (v, eye))


class Base(unittest.TestCase):
    def setUp(self):
        self.random_state = torch.get_rng_state()
        torch.manual_seed(2026)

    def tearDown(self):
        torch.set_rng_state(self.random_state)


class Attention(Base):
    def test_paper_example(self):
        net = known_head(SelfAttention(2, 1, 2).double())
        x = torch.eye(2, dtype=torch.float64).unsqueeze(0).requires_grad_()
        y, p = net(x)
        close(p[0], x.new_tensor([[.5, .5], [.25, .75]]), "先核对每行的权重")
        close(y[0], x.new_tensor([[1, 2], [.5, 3]]), "核对两个加权平均")
        y[0, 1, 0].backward()
        close(net.q.weight.grad, x.new_tensor([[0, -.375 * math.log(3)]]), "查询梯度")
        close(net.k.weight.grad, x.new_tensor([[.375, -.375]]), "键梯度")
        close(net.v.weight.grad, x.new_tensor([[.25, .75], [0, 0]]), "值梯度")

    def test_weights_output_and_backward(self):
        net = SelfAttention(5, 3, 2).double()
        self.assertEqual({n for n, _ in net.named_parameters()}, {"q.weight","k.weight","v.weight"})
        for causal in (False, True):
            x = torch.randn(2, 4, 5, dtype=torch.float64, requires_grad=True)
            y, p = net(x, causal=causal)
            ref_y, ref_p = attention_oracle(net, x, causal)
            close(p, ref_p, "逐项权重不同。检查缩放、归一化轴及掩码方向")
            close(y, ref_y, "核对权重与值的相乘顺序")
            probe = torch.randn_like(y)
            inputs = (x, *net.parameters())
            actual = torch.autograd.grad(y, inputs, probe, retain_graph=True)
            expected = torch.autograd.grad(ref_y, inputs, probe)
            for label, g, r in zip(("x", "q", "k", "v"), actual, expected):
                close(g, r, "梯度不一致 " + label)

    def test_future_and_order(self):
        net = SelfAttention(5, 3, 2).double()
        x = torch.randn(2, 4, 5, dtype=torch.float64)
        y, p = net(x, causal=True)
        self.assertEqual(p.triu(1).count_nonzero().item(), 0, "未来权重必须严格为零")
        other = x.clone()
        other[:, -1] += 6
        close(net(other, True)[0][:, :-1], y[:, :-1], "最后一个词改变了前缀")
        y, p = net(x)
        perm = [2, 0, 3, 1]
        a, b = net(x[:, perm])
        close(a, y[:, perm], "无位置编码、无掩码时，输出应跟随输入换行")
        close(b, p[:, perm][:, :, perm], "查询轴和键轴都要跟着换序")
        a, b = net(x[:, :1], True)
        close(b, torch.ones_like(b), "单词元的唯一权重应为1")
        close(a, net.v(x[:, :1]), "单词元应直接取值")


class LoRA(Base):
    def test_two_gradients(self):
        base = nn.Linear(3, 2, bias=False).double()
        x = torch.tensor([[2., 1., 1.]], dtype=torch.float64, requires_grad=True)
        with torch.no_grad():
            base.weight.copy_(x.new_tensor([[1, 0, -1], [0, 2, 1]]))
        w = base.weight.detach().clone()
        layer = LoRALinear(base, 1, 2)
        self.assertFalse(base.weight.requires_grad, "基础权重仍然可训练")
        self.assertGreater(layer.A.abs().sum().item(), 0, "A 不应全零初始化")
        close(layer.B, torch.zeros_like(layer.B), "B 应从零开始")
        close(layer(x), base(x), "初始化就改变了原输出")
        with torch.no_grad():
            layer.A.copy_(x.new_tensor([[1, 2, -1]]))
        g = x.new_tensor([[1, 2]])
        layer(x).backward(g)
        close(layer.A.grad, torch.zeros_like(layer.A), "首步 A 梯度应为零")
        close(layer.B.grad, x.new_tensor([[6], [12]]), "首步 B 梯度，检查 alpha/r")
        close(x.grad, g @ w, "冻结参数不能切断输入梯度")
        self.assertIsNone(base.weight.grad)
        with torch.no_grad():
            layer.B.add_(layer.B.grad, alpha=-1/12)
        layer.zero_grad(set_to_none=True)
        x.grad = None
        y = layer(x)
        close(y, x.new_tensor([[-2, -3]]), "第一次更新后的前向值")
        y.backward(g)
        close(layer.A.grad, x.new_tensor([[-10, -5, -5]]), "第二次反传的 A 梯度")
        close(base.weight, w, "冻结权重发生了变化")

    def test_non_square_merged_bias(self):
        base = nn.Linear(5, 3, bias=True).double()
        layer = LoRALinear(base, 2, 6)
        self.assertEqual(tuple(layer.A.shape), (2, 5))
        self.assertEqual(tuple(layer.B.shape), (3, 2))
        self.assertEqual({n for n,p in layer.named_parameters() if p.requires_grad}, {"A","B"})
        with torch.no_grad():
            layer.B.normal_()
        x = torch.randn(2, 4, 5, dtype=torch.float64, requires_grad=True)
        w = base.weight.detach().clone()
        expected = w + 3 * layer.B @ layer.A
        close(layer.effective_weight(), expected, "合并时检查因子顺序和缩放")
        close(layer.effective_weight(), expected, "重复读取累加了增量")
        y = layer(x)
        target = F.linear(x, expected, base.bias)
        close(y, target, "合并后不一致，检查偏置是否重复")
        probe = torch.randn_like(y)
        inputs = (x, layer.A, layer.B)
        for a, b in zip(torch.autograd.grad(y,inputs,probe), torch.autograd.grad(target,inputs,probe)):
            close(a, b, "输入或两个小矩阵的梯度不符")
        close(base.weight, w, "合并污染了原权重")


class Connect(Base):
    def test_shared_head(self):
        net = SelfAttention(5, 3, 2).double()
        before = deepcopy(net.state_dict())
        x = torch.randn(2, 4, 5, dtype=torch.float64)
        branch = adapt(net, LoRALinear, rank=2, alpha=4)
        self.assertIsNot(net, branch, "请在副本上注入")
        self.assertTrue(all(p.requires_grad for p in net.parameters()), "原模型的状态被修改")
        self.assertEqual({k for k,p in branch.named_parameters() if p.requires_grad},
                         {"q.A","q.B","v.A","v.B"})
        self.assertEqual(sum(p.numel() for p in branch.parameters() if p.requires_grad), 30)
        y0, p0 = net(x, True)
        y, p = branch(x, True)
        close(y, y0, "安装适配器后，初始前向变了")
        close(p, p0, "初始注意力权重变了")
        (y * torch.randn_like(y)).sum().backward()
        for mod in (branch.q, branch.v):
            self.assertGreater(mod.B.grad.norm().item(), 0)
            self.assertEqual(mod.A.grad.norm().item(), 0)
        # 给两个分支不同且非零的增量，避免零初始化掩盖合并错误。
        with torch.no_grad():
            branch.q.B.normal_()
        yq, pq = branch(x, True)
        self.assertFalse(torch.allclose(pq, p0), "改 Q 后这组数据的权重应改变")
        with torch.no_grad():
            branch.v.B.normal_()
        yv, pv = branch(x, True)
        close(pv, pq, "仅改 V 不应改变同一层的注意力权重")
        self.assertFalse(torch.allclose(yv, yq))
        snapshot = deepcopy(branch.state_dict())
        for _ in range(2):
            merged = merged_copy(branch)
            for part in (merged.q, merged.v):
                self.assertIsInstance(part, nn.Linear)
            for causal in (False, True):
                actual = merged(x, causal)
                for a, b in zip(actual, branch(x, causal)):
                    close(a, b, "检查 q 与 v 是否都合并且只合并一次")
            for name, value in branch.state_dict().items():
                close(value, snapshot[name], "修改了训练分支")
        for name, value in net.state_dict().items():
            close(value, before[name], "污染原模型")
