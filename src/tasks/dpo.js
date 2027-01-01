export default {
  "id": "dpo",
  "label": "单对偏好损失",
  "file": "dpo.py",
  "goal": "p 与 ref 各含两个正数，按胜者、败者顺序给出当前策略与参考策略的整句概率。beta 为正。返回一对回答的 DPO 损失，使用自然对数。",
  "inputs": [
    "p · 当前策略的 [优选概率, 拒选概率]",
    "ref · 参考策略的同一对正概率",
    "beta · 正系数"
  ],
  "output": "稳定计算的单对 DPO 损失。",
  "hints": [
    "先各自比较优选和拒选的对数概率差。",
    "减掉参考的差，乘 beta 得 m。令 x = -m，返回 max(x,0) + log(1 + exp(-abs(x)))。"
  ],
  "starter": "import math\n\ndef solve(p, ref, beta):\n    # 先各自比较优选和拒选的对数概率差。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(p, ref, beta):\n    gain = [math.log(a)-math.log(b) for a,b in zip(p,ref)]\n    x = -beta*(gain[0]-gain[1])\n    return max(x,0)+math.log(1+math.exp(-abs(x)))",
  "cases": [
    [
      "对数优势增加",
      [
        [
          0.3,
          0.05
        ],
        [
          0.2,
          0.1
        ],
        1
      ],
      0.287682072,
      "先各自比较优选和拒选的对数概率差。"
    ],
    [
      "相同策略",
      [
        [
          0.2,
          0.1
        ],
        [
          0.2,
          0.1
        ],
        0.25
      ],
      0.693147181,
      "减掉参考的差，乘 beta 得 m。令 x = -m，返回 max(x,0) + log(1 + exp(-abs(x)))。"
    ],
    [
      "反向偏好",
      [
        [
          0.1,
          0.2
        ],
        [
          0.2,
          0.1
        ],
        0.5
      ],
      1.098612289,
      "减掉参考的差，乘 beta 得 m。令 x = -m，返回 max(x,0) + log(1 + exp(-abs(x)))。"
    ],
    [
      "两项都下降",
      [
        [
          0.1,
          0.025
        ],
        [
          0.2,
          0.1
        ],
        1
      ],
      0.4054651081081644,
      "相对赔率从 2 增至 4，仍会降低损失。"
    ]
  ],
  "types": "fractions fractions pos"
}
