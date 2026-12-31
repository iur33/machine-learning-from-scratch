export default {
  "id": "flash",
  "label": "流式计算注意力输出",
  "file": "flash.py",
  "goal": "按顺序读取每对标量分数和值，计算稳定的 Softmax 加权平均。尝试只保留最大值、分母、分子三个状态。样例能检查结果，额外空间请自行检查。",
  "inputs": [
    "scores　非空分数列表。",
    "values　同样长度的标量值列表。"
  ],
  "output": "每个前缀的加权平均值列表，包括读完第一个元素的结果。",
  "hints": [
    "第一个元素的输出就是它自己的值。",
    "每当最大值变大，都要对旧分子和旧分母乘以相同的缩放系数。"
  ],
  "starter": "import math\n\ndef solve(scores, values):\n    # 第一个元素的输出就是它自己的值。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(scores, values):\n    m = scores[0]\n    den = num = 0.0\n    out = []\n    for s, v in zip(scores, values):\n        new = max(m, s)\n        ratio = math.exp(m - new)\n        weight = math.exp(s - new)\n        num = num * ratio + weight * v\n        den = den * ratio + weight\n        m = new\n        out.append(num / den)\n    return out",
  "cases": [
    [
      "递增大分数",
      [
        [
          1000,
          1001
        ],
        [
          2,
          4
        ]
      ],
      [
        2,
        3.4621171572600096
      ],
      "先减最大值再求指数。"
    ],
    [
      "相同分数",
      [
        [
          2,
          2,
          2
        ],
        [
          0,
          4,
          -1
        ]
      ],
      [
        0,
        2,
        1
      ],
      "同分时退化成累积平均。"
    ],
    [
      "新旧交替",
      [
        [
          0,
          -0.6931471805599453,
          0.6931471805599453
        ],
        [
          1,
          4,
          2
        ]
      ],
      [
        1,
        2,
        2
      ],
      "旧项和新项都要换到相同基准。"
    ],
    [
      "低分干扰",
      [
        [
          0,
          -1000
        ],
        [
          1,
          100
        ]
      ],
      [
        1,
        1
      ],
      "第二项指数下溢到零，不影响答案。"
    ]
  ],
  "types": "row row"
}
