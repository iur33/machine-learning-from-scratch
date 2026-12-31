export default {
  "id": "kl",
  "label": "按正确的方向计算 KL",
  "file": "kl.py",
  "goal": "输入两个等长的概率列表 p、q，q 均为正数。返回从 p 到 q 的 KL 散度，使用自然对数。p 中为零的项按零计。",
  "inputs": [
    "p · 目标分布，允许零",
    "q · 每项均为正的预测分布"
  ],
  "output": "目标到预测的 KL 散度，单位 nat。",
  "hints": [
    "按 p 的权重取期望。",
    "跳过 p=0 的项，不要对 0 取对数。"
  ],
  "starter": "import math\n\ndef solve(p, q):\n    # 按 p 的权重取期望。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(p, q):\n    return sum(a*math.log(a/b) for a,b in zip(p,q) if a>0)",
  "cases": [
    [
      "小概率低估",
      [
        [
          0.9,
          0.1
        ],
        [
          0.99,
          0.01
        ]
      ],
      0.144479347,
      "按 p 的权重取期望。"
    ],
    [
      "确定性目标",
      [
        [
          1,
          0
        ],
        [
          0.5,
          0.5
        ]
      ],
      0.693147181,
      "跳过 p=0 的项，不要对 0 取对数。"
    ],
    [
      "分布相同",
      [
        [
          0.2,
          0.3,
          0.5
        ],
        [
          0.2,
          0.3,
          0.5
        ]
      ],
      0,
      "跳过 p=0 的项，不要对 0 取对数。"
    ],
    [
      "方向反转",
      [
        [
          0.99,
          0.01
        ],
        [
          0.9,
          0.1
        ]
      ],
      0.07133122707634122,
      "换方向要重新加权，并重新计算比值。"
    ]
  ],
  "types": "dist dist"
}
