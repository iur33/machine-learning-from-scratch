"""5.5 手写解码语言模型，复用 4.5 的 Block。所有输入行均无内部填充。"""
import torch
from torch import nn
from .block import Block, RMSNorm


class MiniGPT(nn.Module):
    def __init__(self, vocab, width, heads, hidden, layers):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads, hidden) for _ in range(layers))
        self.final = RMSNorm(width)
        self.readout = nn.Linear(width, vocab, bias=False)

    def forward(self, ids, past=None):
        """ids 是 [B,Tnew] 的整数编号。每层有独立缓存，返回 logits 和新缓存。"""
        if past is not None and len(past) != len(self.blocks):
            raise ValueError("每层应各有一份缓存")
        x = self.embed(ids)
        new = []
        for i, layer in enumerate(self.blocks):
            x, kv = layer(x, None if past is None else past[i])
            new.append(kv)
        return self.readout(self.final(x)), new

    @torch.no_grad()
    def greedy(self, ids, steps, cache=True):
        """固定步数的贪心解码。返回包含原始提示的整个 token 张量。"""
        past = None
        for _ in range(steps):
            chunk = ids[:, -1:] if past is not None else ids
            logits, new = self(chunk, past)
            past = new if cache else None
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            ids = torch.cat((ids, nxt), dim=1)
        return ids
