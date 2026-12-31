export default {
  "id": "activations",
  "label": "拆开 SwiGLU",
  "file": "activations.py",
  "goal": "给定两个已经过线性投影的等长向量 g 和 v，逐项计算 SiLU(g) 乘 v。暂不做下投影。正负大分数也要稳定。",
  "inputs": [
    "g · 门分支分数",
    "v · 内容分支，不做激活"
  ],
  "output": "与输入等长的实数列表。",
  "hints": [
    "把 SiLU(x) 拆成 x 乘 sigmoid(x)。",
    "负分数用 exp(x)/(1+exp(x)) 计算 sigmoid，避免 exp(1000)。"
  ],
  "starter": "import math\n\ndef solve(g, v):\n    # 把 SiLU(x) 拆成 x 乘 sigmoid(x)。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(g, v):\n    out = []\n    for a, b in zip(g, v):\n        p = 1/(1+math.exp(-a)) if a >= 0 else math.exp(a)/(1+math.exp(a))\n        out.append(a*p*b)\n    return out",
  "cases": [
    [
      "门与内容分工",
      [
        [
          0,
          1,
          -1
        ],
        [
          4,
          2,
          -2
        ]
      ],
      [
        0,
        1.462117157,
        0.537882843
      ],
      "两个向量的角色不能对调。"
    ],
    [
      "方向保留",
      [
        [
          1,
          -1
        ],
        [
          -1,
          1
        ]
      ],
      [
        -0.731058579,
        -0.268941421
      ],
      "SiLU 的负半轴不会全部归零。"
    ],
    [
      "别丢掉因子",
      [
        [
          2
        ],
        [
          3
        ]
      ],
      [
        5.284782468
      ],
      "乘门值之前还有一次 x。"
    ],
    [
      "极端值",
      [
        [
          -1000,
          1000
        ],
        [
          2,
          -1
        ]
      ],
      [
        0,
        -1000
      ],
      "负数改用 exp(x) 一侧。"
    ]
  ],
  "types": "row row"
}
