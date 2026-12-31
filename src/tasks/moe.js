export default {
  "id": "moe",
  "label": "按门控分数合并专家输出",
  "file": "moe.py",
  "goal": "单个词元有 E 个候选专家。选分数最高的 k 个，对选中者做稳定 Softmax，返回标量加权和及入选编号。并列时编号小者优先。",
  "inputs": [
    "s　路由分数，v　对应的专家标量输出。",
    "k　介于 1 和专家数之间。"
  ],
  "output": "返回 [加权和, 入选编号列表]，编号按分数降序。",
  "hints": [
    "把负分数和编号组成排序键。",
    "只对入选分数求归一化。"
  ],
  "starter": "import math\n\ndef solve(s, v, k):\n    # 把负分数和编号组成排序键。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(s, v, k):\n    pick = sorted(range(len(s)), key=lambda i:(-s[i],i))[:k]\n    w = [math.exp(s[i]-s[pick[0]]) for i in pick]\n    y = sum(a*v[i] for a,i in zip(w,pick))/sum(w)\n    return [y,pick]",
  "cases": [
    [
      "两个专家",
      [
        [
          0,
          1.0986122886681098,
          -1
        ],
        [
          2,
          6,
          100
        ],
        2
      ],
      [
        5,
        [
          1,
          0
        ]
      ],
      "选中者的概率为 3/4 与 1/4。"
    ],
    [
      "并列",
      [
        [
          2,
          2,
          2
        ],
        [
          1,
          2,
          3
        ],
        1
      ],
      [
        1,
        [
          0
        ]
      ],
      "同分优先第 0 个。"
    ],
    [
      "极大分数",
      [
        [
          1000,
          0,
          1000
        ],
        [
          2,
          6,
          4
        ],
        2
      ],
      [
        3,
        [
          0,
          2
        ]
      ],
      "先减最大值。"
    ]
  ],
  "types": "row row count"
}
