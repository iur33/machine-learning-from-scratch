export default {
  "id": "schedule",
  "label": "全局梯度裁剪",
  "file": "schedule.py",
  "goal": "把两个参数的梯度拼起来看成一个向量。若它的二范数超过正阈值 c，按同一个系数缩短两个梯度，保持方向。",
  "inputs": [
    "a · 第一组梯度",
    "b · 第二组梯度，长度可不同",
    "c · 正的范数上限"
  ],
  "output": "按原顺序返回两个列表 [裁剪后的 a, 裁剪后的 b]。",
  "hints": [
    "所有坐标的平方和只开一次根号。",
    "整体范数未超限时，包括全零情形，直接保留原值。"
  ],
  "starter": "import math\n\ndef solve(a, b, c):\n    # 所有坐标的平方和只开一次根号。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(a, b, c):\n    n = math.sqrt(sum(v*v for v in a+b))\n    s = c/n if n > c else 1\n    return [[s*x for x in a],[s*x for x in b]]",
  "cases": [
    [
      "3、4、5 三角形",
      [
        [
          3,
          0
        ],
        [
          -4
        ],
        2
      ],
      [
        [
          1.2,
          0
        ],
        [
          -1.6
        ]
      ],
      "两组统一缩放 0.4。"
    ],
    [
      "全零",
      [
        [
          0
        ],
        [
          0,
          0
        ],
        1
      ],
      [
        [
          0
        ],
        [
          0,
          0
        ]
      ],
      "先比较大小，避免除零。"
    ],
    [
      "无需缩放",
      [
        [
          1,
          -2
        ],
        [
          2
        ],
        4
      ],
      [
        [
          1,
          -2
        ],
        [
          2
        ]
      ],
      "不要把小梯度放大。"
    ],
    [
      "两组都未单独超限",
      [
        [
          3
        ],
        [
          4
        ],
        4
      ],
      [
        [
          2.4
        ],
        [
          3.2
        ]
      ],
      "每个分量都没有超限也可能发生全局裁剪。"
    ]
  ],
  "types": "row row pos"
}
