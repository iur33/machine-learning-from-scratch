export default {
  "id": "rnn",
  "label": "标量循环单元",
  "file": "rnn.py",
  "goal": "xs 是按时间排列的输入序列。初始隐藏状态为 0，输入权重 u、递归权重 w 和偏置 b 均为标量。使用 tanh，按时间返回全部隐藏状态。",
  "inputs": [
    "xs · 按时间排列的标量输入",
    "u · 当前输入的权重",
    "w · 上一隐藏态的权重",
    "b · 偏置"
  ],
  "output": "与序列等长的隐藏状态列表。",
  "hints": [
    "每个时间步读取旧的 h，再更新它。",
    "tanh 作用于输入、循环项和偏置的总和。"
  ],
  "starter": "import math\n\ndef solve(xs, u, w, b):\n    # 每个时间步读取旧的 h，再更新它。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(xs, u, w, b):\n    h, out = 0, []\n    for x in xs:\n        h = math.tanh(u*x + w*h + b)\n        out.append(h)\n    return out",
  "cases": [
    [
      "输入消失后",
      [
        [
          1,
          0
        ],
        1,
        0.5,
        0
      ],
      [
        0.761594156,
        0.363399484
      ],
      "每个时间步读取旧的 h，再更新它。"
    ],
    [
      "零输入与零偏置",
      [
        [
          0,
          0
        ],
        2,
        1,
        0
      ],
      [
        0,
        0
      ],
      "tanh 作用于输入、循环项和偏置的总和。"
    ],
    [
      "不依赖历史",
      [
        [
          1,
          -1
        ],
        1,
        0,
        1
      ],
      [
        0.96402758,
        0
      ],
      "tanh 作用于输入、循环项和偏置的总和。"
    ],
    [
      "反向影响",
      [
        [
          1,
          0,
          0
        ],
        1,
        -1,
        0
      ],
      [
        0.761594156,
        -0.642014992,
        0.566269976
      ],
      "负循环系数让状态变号。"
    ]
  ],
  "types": "row n n n"
}
