export default {
  "id": "pg",
  "label": "REINFORCE 替代损失",
  "file": "pg.py",
  "goal": "p 是每步实际选中动作的概率列表，均为正。returns 是从当步算起的回报，baseline 是各步基线。乘上从 0 次幂开始的外层折扣，按时间求和，返回最小化用的损失。",
  "inputs": [
    "p · 每次实际动作的正概率，至多 1",
    "returns · 从各步开始的回报",
    "baseline · 对应各步的基线",
    "gamma · 外层折扣"
  ],
  "output": "返回批量为一时的标量替代损失。",
  "hints": [
    "取自然对数后乘以回报与基线之差。",
    "折扣从 0 次方开始，整体取负。"
  ],
  "starter": "import math\n\ndef solve(p, returns, baseline, gamma):\n    # 取自然对数后乘以回报与基线之差。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(p, returns, baseline, gamma):\n    return -sum(gamma**i*(g-b)*math.log(x)\n                for i,(x,g,b) in enumerate(zip(p,returns,baseline)))",
  "cases": [
    [
      "时间折扣",
      [
        [
          0.5,
          0.5
        ],
        [
          3,
          1
        ],
        [
          2,
          2
        ],
        0.5
      ],
      0.34657359,
      "取自然对数后乘以回报与基线之差。"
    ],
    [
      "负优势",
      [
        [
          0.25
        ],
        [
          0
        ],
        [
          1
        ],
        1
      ],
      -1.38629436,
      "折扣从 0 次方开始，整体取负。"
    ],
    [
      "完全抵消",
      [
        [
          0.2,
          0.1
        ],
        [
          1,
          2
        ],
        [
          1,
          2
        ],
        0.9
      ],
      0,
      "折扣从 0 次方开始，整体取负。"
    ],
    [
      "零折扣",
      [
        [
          0.5,
          0.1
        ],
        [
          1,
          2
        ],
        [
          0,
          0
        ],
        0
      ],
      0.6931471805599453,
      "时间零位置的外层权重是 1。"
    ]
  ],
  "types": "fractions row row rate"
}
