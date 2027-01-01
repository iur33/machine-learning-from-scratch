export default {
  "id": "rlhf",
  "label": "成对奖励损失",
  "file": "rlhf.py",
  "goal": "两列分数 good、bad 分别属于每对回答的胜者和败者。返回平均负对数似然。为了避免指数溢出，可用 max(x,0) 加 log(1+exp(-abs(x))) 实现 softplus。",
  "inputs": [
    "good · 同题优选回答的奖励",
    "bad · 按相同顺序排列的拒选奖励"
  ],
  "output": "每对胜负偏好的负对数似然均值。",
  "hints": [
    "胜率的 logit 等于优选分减拒选分。",
    "对负分差 x = bad - good 求 softplus，即 max(x,0) + log(1 + exp(-abs(x)))。"
  ],
  "starter": "import math\n\ndef solve(good, bad):\n    # 胜率的 logit 等于优选分减拒选分。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(good, bad):\n    total = 0\n    for g,b in zip(good,bad):\n        x = b-g\n        total += max(0,x) + math.log(1+math.exp(-abs(x)))\n    return total/len(good)",
  "cases": [
    [
      "两个回答同分",
      [
        [
          0
        ],
        [
          0
        ]
      ],
      0.693147181,
      "胜率的 logit 等于优选分减拒选分。"
    ],
    [
      "极端逆序",
      [
        [
          -1000
        ],
        [
          0
        ]
      ],
      1000,
      "对负分差 x = bad - good 求 softplus，即 max(x,0) + log(1 + exp(-abs(x)))。"
    ],
    [
      "配对再平均",
      [
        [
          1.0986122886681098,
          0
        ],
        [
          0,
          0
        ]
      ],
      0.4904146265,
      "对负分差 x = bad - good 求 softplus，即 max(x,0) + log(1 + exp(-abs(x)))。"
    ],
    [
      "平移不影响胜率",
      [
        [
          1001
        ],
        [
          1000
        ]
      ],
      0.31326168751822286,
      "只使用同题分差。"
    ]
  ],
  "types": "row row"
}
