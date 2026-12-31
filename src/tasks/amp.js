export default {
  "id": "amp",
  "label": "还原梯度再裁剪",
  "file": "amp.py",
  "goal": "给出已缩放的一维梯度、正缩放倍数、正阈值。先还原，若向量的二范数超出阈值，整体等比缩小到阈值。不要对每个元素分别裁剪。",
  "inputs": [
    "g · 有限缩放梯度",
    "scale · 还原时的除数",
    "limit · 全局二范数上限"
  ],
  "output": "保持形状与方向的浮点数列表。",
  "hints": [
    "先除 scale，再算长度。",
    "长度为零也属于未超限，不要除以零。"
  ],
  "starter": "import math\n\ndef solve(g, scale, limit):\n    # 先除 scale，再算长度。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(g, scale, limit):\n    v = [x/scale for x in g]\n    size = math.sqrt(sum(x*x for x in v))\n    return [x*limit/size for x in v] if size>limit else v",
  "cases": [
    [
      "三四五比例",
      [
        [
          24,
          -32
        ],
        8,
        2.5
      ],
      [
        1.5,
        -2
      ],
      "原范数为 5。"
    ],
    [
      "小梯度",
      [
        [
          6,
          8
        ],
        10,
        2
      ],
      [
        0.6,
        0.8
      ],
      "还原后长度只有 1。"
    ],
    [
      "零向量",
      [
        [
          0,
          0,
          0
        ],
        32,
        1
      ],
      [
        0,
        0,
        0
      ],
      "零梯度不需要放大。"
    ],
    [
      "小于一的缩放",
      [
        [
          0.5
        ],
        0.5,
        0.5
      ],
      [
        0.5
      ],
      "除数也可能小于 1。"
    ]
  ],
  "types": "row pos pos"
}
