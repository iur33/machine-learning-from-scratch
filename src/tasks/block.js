export default {
  "id": "block",
  "label": "两次残差相加",
  "file": "block.py",
  "goal": "x 是单个词元向量。用 RMSNorm 作为前置归一化，增益为 1，忽略稳定项，零向量归一化为零。用乘标量 a 和 b 模拟两个子层，依次执行归一化、子层、残差加法，返回最终向量。",
  "inputs": [
    "x　单个词的特征列表。",
    "a、b　两个分支各自的乘数，允许为负。"
  ],
  "output": "和输入等长的一维列表。",
  "hints": [
    "先归一化整行，再乘 a，加回原值。",
    "第二次归一化必须读取更新后的中间值。"
  ],
  "starter": "import math\n\ndef solve(x, a, b):\n    # 先归一化整行，再乘 a，加回原值。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(x, a, b):\n    for scale in (a,b):\n        rms = math.sqrt(sum(t*t for t in x)/len(x)) or 1\n        x = [t+scale*t/rms for t in x]\n    return x",
  "cases": [
    [
      "正同向",
      [
        [
          1,
          -1
        ],
        2,
        3
      ],
      [
        6,
        -6
      ],
      "先归一化整行，再乘 a，加回原值。"
    ],
    [
      "零向量",
      [
        [
          0,
          0
        ],
        1,
        1
      ],
      [
        0,
        0
      ],
      "第二次归一化必须读取更新后的中间值。"
    ],
    [
      "恒等路径",
      [
        [
          3,
          4
        ],
        0,
        0
      ],
      [
        3,
        4
      ],
      "第二次归一化必须读取更新后的中间值。"
    ],
    [
      "翻转方向",
      [
        [
          1,
          1
        ],
        -2,
        1
      ],
      [
        -2,
        -2
      ],
      "第二次归一化必须读取更新后的中间值。"
    ],
    [
      "均方根不是范数",
      [
        [
          0,
          2
        ],
        1,
        0
      ],
      [
        0,
        3.414213562373095
      ],
      "平方和还需除以特征数，再开平方。"
    ]
  ],
  "types": "row n n"
}
