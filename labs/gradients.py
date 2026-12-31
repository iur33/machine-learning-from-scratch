"""把书中能手算的导数同自动求导、独立的标量中心差分逐项对照。

python -m labs.gradients attention
python -m labs.gradients all --step 1e-5
只读取参考实现，使用 CPU 和双精度。不会修改练习或进度。
"""
import argparse
import math

import torch

from .solutions import attention, dpo, grpo, lora, pg, ppo, softmax


def tensor(data, grad=False):
    return torch.tensor(data, dtype=torch.float64, device="cpu", requires_grad=grad)


def with_value(param, values):
    with torch.no_grad():
        param.copy_(tensor(values).reshape_as(param))


def compare(title, names, loss, variables, pencil, forward, step):
    """forward 只用 Python 标量。一次只移动一个坐标，其余坐标保持不动。"""
    xs = [e for t in variables for e in t.detach().flatten().tolist()]
    grads = torch.autograd.grad(loss, variables)
    actual = [e for t in grads for e in t.detach().flatten().tolist()]
    if not math.isclose(loss.item(), forward(*xs), rel_tol=1e-10, abs_tol=1e-10):
        raise ArithmeticError(title + " 前向就有差异")
    print(f"\n{title}     标量值 {loss.item():.9f}")
    print("坐标           手算          自动求导        中心差分       最大绝对误差")
    rows = []
    for i, (name, expected, ad) in enumerate(zip(names, pencil, actual, strict=True)):
        plus, minus = xs.copy(), xs.copy()
        plus[i] += step
        minus[i] -= step
        fd = (forward(*plus) - forward(*minus)) / (2 * step)
        err = max(abs(expected - ad), abs(expected - fd), abs(fd - ad))
        print(f"{name:<10s} {expected:13.8f}  {ad:13.8f}  {fd:13.8f}  {err:.2e}")
        if not math.isfinite(fd) or not math.isfinite(ad) or err > 2e-7:
            raise ArithmeticError(title + " " + name + " 检查前向、符号和差分步长")
        rows.append(err)
    return rows


def check_ce(h):
    z = tensor([[math.log(2), 0, 0]], True)
    value, _ = softmax.ce(z, tensor([[0, 1, 0]]))

    def single(a, b, c):
        return -math.log(math.exp(b) / (math.exp(a) + math.exp(b) + math.exp(c)))

    return compare("1.3 交叉熵，真实类别编号 1", ["z0", "z1", "z2"], value, [z],
                   [.5, -.75, .25], single, h)


def check_attention(h):
    model = attention.SelfAttention(2, 1, 2).double()
    t = math.log(3)
    q, k, v = model.q.weight, model.k.weight, model.v.weight
    with_value(q, [0, 1])
    with_value(k, [0, t])
    with_value(v, [2, 0, 0, 4])
    out, _ = model(torch.eye(2, dtype=torch.float64).unsqueeze(0))

    def single(q1, q2, k1, k2, v11, v12, v21, v22):
        # X 是单位阵。取第二行第一个输出，第一行的查询和第二个值坐标均无影响。
        left, right = math.exp(q2 * k1), math.exp(q2 * k2)
        return (left * v11 + right * v12) / (left + right)

    return compare("4.1 取第二行第一项，按 Linear 权重存储顺序",
                   ["Q1", "Q2", "K1", "K2", "V11", "V12", "V21", "V22"],
                   out[0, 1, 0], [q, k, v], [0, -.375*t, .375, -.375, .25, .75, 0, 0],
                   single, h)


def check_lora(h):
    base = torch.nn.Linear(3, 2, bias=False).double()
    with_value(base.weight, [1, 0, -1, 0, 2, 1])
    layer = lora.LoRALinear(base, 1, 2)
    with_value(layer.A, [1, 2, -1])

    def single(a, b, c, d, e):
        u = 2*a+b+c
        y1, y2 = 1+2*d*u, 3+2*e*u
        return y1+2*y2

    errs = []
    for index, branch, da in [(1, [0, 0], [0, 0, 0]), (2, [-.5, -1], [-10, -5, -5])]:
        # 第二个点是 B 以 1/12 为步长做一次 SGD 后的位置。
        with_value(layer.B, branch)
        y = layer(tensor([[2, 1, 1]]))
        errs += compare(f"6.2 LoRA 第 {index} 次反传", ["A1", "A2", "A3", "B1", "B2"],
                        y[0, 0] + 2*y[0, 1], [layer.A, layer.B], da + [6, 12], single, h)
    return errs


def check_pg(h):
    z = tensor([0, math.log(1.5)], True)
    reward, _ = pg.exact_bandit(z, tensor([1, 1.3]))

    def single(a, b):
        return 1 + .3 / (1+math.exp(a-b))

    return compare("7.4 枚举两个动作，求期望奖励的上升方向", ["submit", "check"],
                   reward, [z], [-.072, .072], single, h)


def check_ppo(h):
    ratio = tensor([[1.5, .5, 1.5, .5]], True)
    a = tensor([[2, 2, -2, -2]])
    old = torch.full_like(ratio, math.log(.4))
    loss, _, _ = ppo.clipped_loss(old+ratio.log(), old, a, torch.ones_like(ratio).bool())

    def single(w, x, y, z):
        # 正优势只限制上界，负优势只限制下界。教材表格是逐项收益。
        return (2*min(1.2, w) + 2*min(1.2, x) - 2*max(.8, y) - 2*max(.8, z))

    return compare("8.1 还原四项收益之和，对比值求导", ["r1", "r2", "r3", "r4"],
                   -4*loss, [ratio], [0, 2, -2, 0], single, h)


def check_dpo(h):
    logs = tensor([[math.log(.1), math.log(.025)]], True)
    loss, _ = dpo.dpo_loss(logs, tensor([[.2, .1]]).log(), 1.)

    def single(chosen, rejected):
        return math.log1p(2*math.exp(rejected-chosen))

    return compare("8.3 DPO 对两个整句对数概率求导", ["win", "lose"], loss,
                   [logs], [-1/3, 1/3], single, h)


def check_grpo(h):
    logp = tensor([[[math.log(.25)]*2]*2], True)
    old = logp.detach().clone()
    ref = tensor([[[.125, .25], [.5, .25]]]).log()
    valid = torch.tensor([[[True, True], [True, False]]])
    loss, _, _ = grpo.grpo_loss(logp, old, ref, valid, tensor([[1, -1]]))

    def one(lp, base, adv):
        p = math.exp(lp)
        return .02*(base/p - 1 - math.log(base/p)) - adv*p/.25

    def single(a, b, c, pad):
        # 两条有效长度分别为 2、1。比值在 1 附近，微小扰动不会进入裁剪区。
        return (one(a, .125, 1)+one(b, .25, 1))/4 + one(c, .5, -1)/2

    return compare("8.4 固定采样，先逐回答平均，再平均两条回答",
                   ["y1,t1", "y1,t2", "y2,t1", "padding"], loss, [logp],
                   [-.2475, -.25, .49, 0], single, h)


checks = {"softmax": check_ce, "attention": check_attention, "lora": check_lora,
          "pg": check_pg, "ppo": check_ppo, "dpo": check_dpo, "grpo": check_grpo}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", choices=["all", *checks], nargs="?", default="all")
    parser.add_argument("--step", type=float, default=1e-5, help="每侧的扰动大小，默认 1e-5")
    args = parser.parse_args()
    if not 0 < args.step < .01:
        parser.error("请用大于 0 且小于 0.01 的步长")
    torch.manual_seed(123)
    torch.set_num_threads(1)
    tests = list(checks.values()) if args.topic == "all" else [checks[args.topic]]
    errors = [err for test in tests for err in test(args.step)]
    print(f"\n通过 {len(errors)} 个坐标，最大绝对误差 {max(errors):.3g}。")


if __name__ == "__main__":
    main()
