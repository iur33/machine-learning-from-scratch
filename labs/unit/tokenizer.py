"""5.1 字节级 BPE 教具。词边界由调用方指定，不引入正则预切分。"""
from collections import Counter


def merge(seq, pair, code):
    """自左向右，不重叠地替换整数对，返回新列表。"""
    raise NotImplementedError("请补全 merge")


def learn(words, steps):
    """每个字符串单独作为一个片段，等频取编号对中字典序最小者。"""
    raise NotImplementedError("请补全 learn")


def encode(text, rules):
    """单片段。按训练次序重放规则，不在新输入上学习新规则。"""
    raise NotImplementedError("请补全 encode")


def decode(ids, rules):
    """先拼接字节，最后一次性解码。"""
    raise NotImplementedError("请补全 decode")
