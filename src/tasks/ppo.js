export default {
  "id": "ppo",
  "label": "逐项裁剪再取平均",
  "file": "ppo.py",
  "goal": "ratio 是当前概率除旧概率的列表，adv 是对应的优势，eps 为裁剪宽度。逐项比较原收益和裁剪收益，返回平均收益的相反数。注意负优势。",
  "inputs": [
    "ratio · 每一步新旧动作概率比，非负",
    "adv · 同长的优势列表",
    "eps · 裁剪宽度，0 到 1，不含 1"
  ],
  "output": "逐项取较小收益后，返回负的均值。",
  "hints": [
    "分别计算原比值和裁剪比值。",
    "先各自乘优势，再取较小者。"
  ],
  "starter": "def solve(ratio, adv, eps):\n    # 分别计算原比值和裁剪比值。\n    raise NotImplementedError()",
  "ref": "def solve(ratio, adv, eps):\n    total = 0\n    for r,a in zip(ratio,adv):\n        clipped = max(1-eps,min(1+eps,r))\n        total += min(r*a,clipped*a)\n    return -total/len(adv)",
  "cases": [
    [
      "同一比值，两种符号",
      [
        [
          1.5,
          1.5
        ],
        [
          2,
          -2
        ],
        0.2
      ],
      0.3,
      "分别计算原比值和裁剪比值。"
    ],
    [
      "负优势低端",
      [
        [
          0.5
        ],
        [
          -2
        ],
        0.2
      ],
      1.6,
      "先各自乘优势，再取较小者。"
    ],
    [
      "五个典型区域",
      [
        [
          1.5,
          0.5,
          0.5,
          1.5,
          1
        ],
        [
          2,
          2,
          -2,
          -2,
          2
        ],
        0.2
      ],
      -0.16,
      "先各自乘优势，再取较小者。"
    ],
    [
      "负优势且上侧越界",
      [
        [
          1.8
        ],
        [
          -1
        ],
        0.1
      ],
      1.8,
      "让差动作更常见时应继续惩罚。"
    ]
  ],
  "types": "row row rate"
}
