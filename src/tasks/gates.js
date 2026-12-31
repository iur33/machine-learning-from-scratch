export default {
  "id": "gates",
  "label": "LSTM 的直接记忆路径",
  "file": "gates.py",
  "goal": "每一步已经给出遗忘门 f、输入门 i、候选内容 a、输出门 o，无需重复激活。初始记忆为 c0。返回最后记忆 c、隐藏输出 h 和固定门值时 c 对 c0 的直接导数。",
  "inputs": [
    "c0 · 初始记忆",
    "f · 已激活的遗忘门",
    "i · 输入门",
    "a · 已经经过 tanh 的候选值",
    "o · 输出门"
  ],
  "output": "[最后的 c, 最后的 h, 直接路径导数]。",
  "hints": [
    "c = f*c + i*a，最后才由 o 与 tanh(c) 计算 h。",
    "在固定门值与候选的条件下，每一步对上一步的局部导数为 f。"
  ],
  "starter": "import math\n\ndef solve(c0, f, i, a, o):\n    # c = f*c + i*a，最后才由 o 与 tanh(c) 计算 h。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(c0, f, i, a, o):\n    c, d = c0, 1\n    for keep, write, value in zip(f,i,a):\n        c = keep*c + write*value\n        d *= keep\n    return [c, o[-1]*math.tanh(c), d]",
  "cases": [
    [
      "保留却不读",
      [
        1,
        [
          1
        ],
        [
          0
        ],
        [
          0.5
        ],
        [
          0
        ]
      ],
      [
        1,
        0,
        1
      ],
      "输出门关了仍可保留记忆。"
    ],
    [
      "两步衰减加写入",
      [
        2,
        [
          0.5,
          0.25
        ],
        [
          0,
          1
        ],
        [
          0,
          0.75
        ],
        [
          0.3,
          0.5
        ]
      ],
      [
        1,
        0.380797078,
        0.125
      ],
      "直接导数等于两个遗忘门之积。"
    ],
    [
      "清空再写",
      [
        1,
        [
          0,
          1
        ],
        [
          1,
          0.5
        ],
        [
          -0.5,
          1
        ],
        [
          1,
          1
        ]
      ],
      [
        0,
        0,
        0
      ],
      "第一步已切断初始记忆。"
    ],
    [
      "负数记忆",
      [
        -2,
        [
          0.5
        ],
        [
          0
        ],
        [
          0
        ],
        [
          1
        ]
      ],
      [
        -1,
        -0.761594156,
        0.5
      ],
      "先更新 c，再计算 tanh。"
    ]
  ],
  "types": "n probs probs row probs"
}
