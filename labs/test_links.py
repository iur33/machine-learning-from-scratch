"""联调验收。从原始分数另走一条慢而直观的路径，避免测试重复被测实现。"""
from importlib import import_module
import math
import os

import torch
from torch.nn import functional as F
from labs.test_course import DT, api, gradients
from labs.test_handbook import Base, close


def project(name):
    branch = "solutions" if os.environ.get("BOOK_SOLUTIONS") == "1" else "mini_projects"
    return import_module(f"labs.{branch}.{name}")


def spin(x):
    """把相邻两维视为一个复数，乘单位复数来独立复核旋转。"""
    d = x.size(-1)
    freq = torch.tensor([1 / 10000 ** (j / d) for j in range(0, d, 2)], dtype=DT)
    phase = torch.arange(x.size(-2))[:, None] * freq
    pairs = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
    z = pairs * torch.polar(torch.ones_like(phase), phase)
    return torch.view_as_real(z).flatten(-2)


def observations(groups):
    """包含两端填充、不同回答长度和故意错误地标成目标的填充。"""
    ids = torch.randint(0, 9, (2, groups, 7))
    valid = torch.ones_like(ids, dtype=torch.bool)
    valid[0, :, :2] = False
    valid[1, :, -1] = False
    target = torch.ones_like(valid)
    target[0, :, 3] = False
    target[:, 0, 4] = False
    target[1, :, :2] = False
    target[1, 1, 2:4] = False
    return ids, target, valid


def selected(b, i, ids, target, valid):
    """给出每个有效目标使用的分数位置和词表编号。"""
    for j in range(1, ids.size(-1)):
        if target[b, i, j] and valid[b, i, j] and valid[b, i, j-1]:
            yield j-1, int(ids[b, i, j])


def score(z, token):
    return z[token] - z.logsumexp(0)


class Links(Base):
    def test_stream(self):
        adapter = project("stream")
        q, k, v, wo = (torch.randn(*shape, dtype=DT, requires_grad=True) for shape in
                       [(2, 4, 6, 4), (2, 2, 6, 4), (2, 2, 6, 3), (12, 7)])
        output, (keys, values), trace = adapter.stream(q, k, v, [2, 1, 3], wo)
        self.assertEqual(trace, [2, 3, 6], "分块后记录缓存累计长度")
        close(keys, spin(k), "缓存的键应按全局位置旋转一次，保留两个 KV 头")
        close(values, v, "值不旋转，也不复制头")
        full = F.scaled_dot_product_attention(
            spin(q), spin(k)[:, [0, 0, 1, 1]], v[:, [0, 0, 1, 1]], is_causal=True)
        expected = full.transpose(1, 2).flatten(2) @ wo
        close(output, expected, "分块生成应复现一次完整因果前向")
        gradients(output, expected, (q, k, v, wo), "检查拼接与分块梯度")
        for parts in ([0, 6], [], [1, 4], [3, 4]):
            with self.assertRaises(ValueError):
                adapter.stream(q, k, v, parts, wo)

    def test_tune(self):
        lesson = project("tune")
        model = api("minigpt").MiniGPT(17, 8, 2, 12, 2).double()
        net = lesson.attach(model, 2, 6)
        self.assertTrue(all(p.requires_grad for p in model.parameters()), "不能原地冻结传入的模型")
        self.assertNotEqual(net.embed.weight.data_ptr(), model.embed.weight.data_ptr())
        branches = [getattr(layer, name) for layer in net.blocks
                    for name in ("q", "v", "gate", "up", "down")]
        trainable = {p for p in net.parameters() if p.requires_grad}
        self.assertEqual(trainable, {p for branch in branches for p in (branch.A, branch.B)},
                         "除每层五对低秩矩阵，其他参数都要冻结")
        self.assertEqual(len(trainable), 20)
        ids = torch.tensor([[0, 0, 1, 2, 4, 5], [6, 4, 5, 2, 3, 0]])
        valid = ids != 0
        target = torch.tensor([[1, 1, 1, 0, 1, 1], [0, 0, 1, 1, 1, 1]], dtype=torch.bool)
        before = lesson.forward(net, ids, valid)
        close(before[~valid], torch.zeros_like(before[~valid]), "填充查询不能输出分数")
        close(lesson.forward(net, ids.masked_fill(~valid, 15), valid), before, "填充编号不应影响分数")
        reference = []
        for b in range(2):
            row = ids[b, valid[b]]
            base = model(row[None])[0][0]
            close(before[b, valid[b]], base.detach(), "初始输出与去除填充的原始模型一致")
            for i in range(1, len(row)):
                if target[b, valid[b]][i]:
                    reference.append(-score(base[i-1], row[i]))
        loss, count = lesson.loss(net, ids, valid, target)
        self.assertEqual(int(count), 5)
        close(loss, torch.stack(reference).mean().detach(), "只计五个有合法前缀的回答词")
        loss.backward()
        self.assertTrue(all(p.grad is None for p in net.parameters() if p not in trainable))
        for branch in branches:
            self.assertEqual(branch.scale, 3.)
            close(branch.A.grad, torch.zeros_like(branch.A), "B 初始为零，第一步 A 梯度应为零")
            self.assertGreater(branch.B.grad.abs().sum().item(), 0.)
        with torch.no_grad():
            for branch in branches:
                branch.B.normal_(std=.1)
        after = lesson.forward(net, ids, valid)
        self.assertFalse(torch.allclose(after, before))
        for b in range(2):
            close(after[b, valid[b]], net(ids[b, valid[b]][None])[0][0], "开启适配器后仍应正确处理填充")
        with self.assertRaises(ValueError):
            lesson.loss(net, ids, valid, torch.zeros_like(target))

    def test_preference(self):
        lesson = project("preference")
        ids, target, valid = observations(2)
        policy, base = (torch.randn(2, 2, 7, 9, dtype=DT, requires_grad=True) for _ in range(2))

        def totals(z):
            return torch.stack([torch.stack([
                sum(score(z[b, i, t], word) for t, word in selected(b, i, ids, target, valid))
                for i in range(2)]) for b in range(2)])

        p = totals(policy)
        close(lesson.pair_scores(policy, ids, target, valid), p, "长度不一时仍然用回答对数概率之和")
        gap = p - totals(base.detach())
        expected_margin = .23 * (gap[:, 0] - gap[:, 1])
        expected = F.softplus(-expected_margin).mean()
        loss, margin = lesson.preference(policy, base, ids, target, valid, .23)
        close(margin, expected_margin, "配对顺序和温度")
        close(loss, expected, "逐题偏好损失")
        a, b = torch.autograd.grad(loss, (policy, base), allow_unused=True)
        self.assertIsNone(b, "参考侧不能参与反向传播")
        close(a, torch.autograd.grad(expected, policy)[0], "仅回答位置的梯度")
        target[1, 1] = False
        with self.assertRaises(ValueError):
            lesson.preference(policy, base, ids, target, valid, .23)

    def test_rollout(self):
        lesson = project("rollout")
        ids, target, valid = observations(3)
        policy, old, ref = (torch.randn(2, 3, 7, 9, dtype=DT, requires_grad=True) for _ in range(3))
        rewards = torch.tensor([[0., .25, 1.], [.5, .5, .5]], dtype=DT, requires_grad=True)
        clip, beta = .13, .045
        loss, kl, active, adv = lesson.rollout(policy, old, ref, ids, target, valid, rewards, clip, beta)
        r = rewards.detach()
        expected_adv = (r-r.mean(1)[:, None]) / (r.std(1, unbiased=False)[:, None] + 1e-6)
        close(adv, expected_adv, "按同一提示分组，整体标准差，组内全相等时优势为零")
        self.assertFalse(adv.requires_grad)
        rows, terms, clipped = [], [], 0
        for b in range(2):
            for i in range(3):
                points = []
                a = expected_adv[b, i]
                for t, token in selected(b, i, ids, target, valid):
                    p = score(policy[b, i, t], token)
                    previous = score(old[b, i, t].detach(), token)
                    relative = score(ref[b, i, t].detach(), token) - p
                    penalty = relative.exp() - 1 - relative
                    terms.append(penalty.detach())
                    ratio = (p - previous).exp()
                    cap = (a > 0 and ratio > 1+clip) or (a < 0 and ratio < 1-clip)
                    clipped += int(cap)
                    objective = a*(1+math.copysign(clip, float(a))) if cap else a*ratio
                    points.append(beta*penalty - objective)
                rows.append(torch.stack(points).mean())
        expected = torch.stack(rows).mean()
        close(loss, expected, "不要让长回答仅因词数更多而占更大权重")
        close(kl, torch.stack(terms).mean(), "KL 监控按全部有效词统计")
        self.assertAlmostEqual(float(active), clipped/len(terms), places=6)
        only, *frozen = torch.autograd.grad(loss, (policy, old, ref, rewards), allow_unused=True)
        self.assertEqual(frozen, [None, None, None])
        close(only, torch.autograd.grad(expected, policy)[0], "策略对数概率应只移动一次位置")
        target[1, 2] = False
        with self.assertRaises(ValueError):
            lesson.rollout(policy, old, ref, ids, target, valid, rewards, clip, beta)
