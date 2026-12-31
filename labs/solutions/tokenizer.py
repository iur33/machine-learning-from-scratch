"""5.1 字节级 BPE 教具。词边界由调用方指定，不引入正则预切分。"""
from collections import Counter


def merge(seq, pair, code):
    """自左向右，不重叠地替换整数对，返回新列表。"""
    out, i = [], 0
    while i < len(seq):
        if i+1 < len(seq) and (seq[i], seq[i+1]) == pair:
            out.append(code)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def learn(words, steps):
    """每个字符串单独作为一个片段，等频取编号对中字典序最小者。"""
    rows = [list(w.encode("utf-8")) for w in words]
    rules = []
    for code in range(256, 256+steps):
        counts = Counter((a,b) for row in rows for a,b in zip(row,row[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda p:(-counts[p],p))
        rules.append(pair)
        rows = [merge(row, pair, code) for row in rows]
    return rules


def encode(text, rules):
    """单片段。按训练次序重放规则，不在新输入上学习新规则。"""
    ids = list(text.encode("utf-8"))
    for code,pair in enumerate(rules,256):
        ids = merge(ids,tuple(pair),code)
    return ids


def decode(ids, rules):
    """先拼接字节，最后一次性解码。"""
    vocab = [bytes([i]) for i in range(256)]
    for a,b in rules:
        vocab.append(vocab[a]+vocab[b])
    return b"".join(vocab[i] for i in ids).decode("utf-8")
