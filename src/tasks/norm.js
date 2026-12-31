export default {
  "id": "norm",
  "label": "实现 RMSNorm",
  "file": "norm.py",
  "goal": "输入一个词元的特征列表 x 和逐特征增益 gain。均方加 1e-6 后开方，返回缩放后的特征列表。不要减均值。",
  "inputs": [
    "x · 一个位置的特征列表",
    "gain · 同形逐特征权重"
  ],
  "output": "一个归一化且乘过增益的列表。",
  "hints": [
    "先求平方的平均，不能先求平均再平方。",
    "均方加 1e-6 再开根，最后逐坐标乘上增益。"
  ],
  "starter": "import math\n\ndef solve(x, gain):\n    # 先求平方的平均，不能先求平均再平方。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(x, gain):\n    rms = math.sqrt(sum(v*v for v in x)/len(x)+1e-6)\n    return [v*g/rms for v,g in zip(x,gain)]",
  "cases": [
    [
      "正值、非零均值",
      [
        [
          3,
          4
        ],
        [
          1,
          1
        ]
      ],
      [
        0.848528104,
        1.131370805
      ],
      "先求平方的平均，不能先求平均再平方。"
    ],
    [
      "全零输入",
      [
        [
          0,
          0
        ],
        [
          1,
          2
        ]
      ],
      [
        0,
        0
      ],
      "均方加 1e-6 再开根，最后逐坐标乘上增益。"
    ],
    [
      "不同增益",
      [
        [
          -1,
          1,
          1
        ],
        [
          1,
          2,
          3
        ]
      ],
      [
        -0.9999995,
        1.999999,
        2.9999985
      ],
      "均方加 1e-6 再开根，最后逐坐标乘上增益。"
    ],
    [
      "极小输入检验 epsilon",
      [
        [
          0.001
        ],
        [
          1
        ]
      ],
      [
        0.707106781
      ],
      "确认平滑项加在根号内。"
    ]
  ],
  "types": "row row"
}
