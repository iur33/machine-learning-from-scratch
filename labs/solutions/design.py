"""9.1 先独立写评分器，再与训练代码对照。这里接收已经按第一枚结束符截断的字符串。"""
import re


def key(a, b):
    """验证 0..99 的整数并返回交换不变的元组。"""
    if any(type(n) is not int or not 0 <= n <= 99 for n in (a,b)):
        raise ValueError("要求两个两位范围内的非负整数")
    return min(a,b), max(a,b)


def grade(a, b, text):
    """输入两操作数和完整答案字符串，返回 (格式, 步骤, 结果, 全对, 奖励)。"""
    key(a,b)
    m = re.fullmatch(r"([0-9])/([01])=([0-9]{3})\$", text)
    if m is None:
        return 0,0,0,0,0.
    carry, digit = divmod(a%10 + b%10, 10)
    trace = int((int(m[1]),int(m[2])) == (digit,carry))
    answer = int(int(m[3]) == a+b)
    return 1, trace, answer, trace*answer, .1+.2*trace+.7*answer
