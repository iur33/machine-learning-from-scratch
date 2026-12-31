"""自建两位数加法任务。无数据下载，训练集之间按无序操作数对隔离。"""
from dataclasses import dataclass
import random
import re

VOCAB = "_^$0123456789+?/:="
PAD, BOS, EOS = 0, 1, 2
WIDTH = 8  # 提示长度。回答含终止符也恰有 8 项。
TABLE = {c:i for i,c in enumerate(VOCAB)}
PATTERN = re.compile(r"([0-9])/([01])=([0-9]{3})\$")
SIZES = {"pre":2700, "sft":800, "align":700, "dev":250, "test":600}


def encode(s):
    return [TABLE[c] for c in s]


def decode(row):
    out = ""
    for idx in row:
        out += VOCAB[idx]
        if idx == EOS:
            break
    return out


@dataclass(frozen=True)
class Task:
    x: int
    y: int

    @property
    def key(self):
        return tuple(sorted((self.x, self.y)))

    @property
    def prompt(self):
        return f"^?{self.x:02d}+{self.y:02d}:"

    @property
    def units(self):
        return self.x % 10 + self.y % 10

    @property
    def chain(self):
        return f"{self.units % 10}/{self.units // 10}"

    @property
    def answer(self):
        return f"{self.x+self.y:03d}"

    @property
    def chosen(self):
        return self.chain + "=" + self.answer + "$"

    @property
    def pre(self):
        return f"^{self.x:02d}+{self.y:02d}={self.answer}$"

    def negative(self, kind):
        total = self.x + self.y
        if kind == 0:
            # 错一个十位，不动个位与进位痕迹。
            diff = -10 if self.units >= 10 else 10
            return self.chain + f"={total+diff:03d}$"
        if kind == 1:
            # 末位算错并同步改写结果。
            low = (self.units + 1) % 10
            return f"{low}/{self.units//10}={total//10:02d}{low}$"
        # 只把进位写反，检验学习目标是否覆盖中间步骤。
        return f"{self.units % 10}/{1 - self.units//10}={self.answer}$"


def split(seed):
    rng = random.Random(seed)
    pool = [Task(i,j) if rng.randrange(2) == 0 else Task(j,i)
            for i in range(100) for j in range(i, 100)]
    rng.shuffle(pool)
    data, i = {}, 0
    for key, size in SIZES.items():
        data[key] = pool[i:i+size]
        i += size
    assert len(pool) == i == len({p.key for p in pool})
    return data


def verify(task, text):
    """返回 [格式有效, 个位与进位正确, 最终值正确, 全部正确, 部分奖励]。"""
    match = PATTERN.fullmatch(text)
    if match is None:
        return (0,0,0,0,0.)
    trace = int(text[:3] == task.chain)
    answer = int(match[3] == task.answer)
    return (1,trace,answer,trace*answer,.1 + .2*trace + .7*answer)


def audit():
    data = split(314159)
    seen = set()
    for name in SIZES:
        assert len(data[name]) == SIZES[name]
        for task in data[name]:
            assert task.key not in seen
            seen.add(task.key)
            assert len(task.prompt)==len(task.chosen)==WIDTH
            assert decode(encode(task.chosen))==task.chosen
            assert verify(task,task.chosen)==(1,1,1,1,1.)
            for k in range(3):
                wrong = task.negative(k)
                assert len(wrong)==WIDTH and verify(task,wrong)[3]==0
                assert verify(task,wrong)[0]==1
            for bad in (task.chosen+"0", task.chosen[:-1], task.answer, "_", "$"):
                assert verify(task,bad)[0]==0
    assert Task(28,37).chosen=="5/1=065$"
    print("Data OK:",len(seen),"unique unordered pairs. Three counterexamples per task.")


if __name__=="__main__":
    audit()
