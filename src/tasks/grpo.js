export default {
  "id": "grpo",
  "label": "每个问题独立标准化",
  "file": "grpo.py",
  "goal": "rewards 每行是同一问题的一组奖励。返回同形状的组内优势，每行减均值再除以总体标准差，分母下限为 1e-8。全同分组输出全零。",
  "inputs": [
    "rewards · 二维数值表，每行同一题，至少两列"
  ],
  "output": "每行一个等长的组内优势列表。",
  "hints": [
    "每一行单独求均值与总体标准差。",
    "除数下限 1e-8，完全同分时全部填零。"
  ],
  "starter": "import math\n\ndef solve(rewards):\n    # 每一行单独求均值与总体标准差。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(rewards):\n    out = []\n    for row in rewards:\n        m = sum(row)/len(row)\n        s = math.sqrt(sum((x-m)**2 for x in row)/len(row))\n        out.append([(x-m)/max(s,1e-8) for x in row])\n    return out",
  "cases": [
    [
      "两题独立处理",
      [
        [
          [
            1,
            0,
            1,
            0
          ],
          [
            0,
            0,
            0,
            0
          ]
        ]
      ],
      [
        [
          1,
          -1,
          1,
          -1
        ],
        [
          0,
          0,
          0,
          0
        ]
      ],
      "每一行单独求均值与总体标准差。"
    ],
    [
      "少数成功",
      [
        [
          [
            1,
            0,
            0,
            0
          ]
        ]
      ],
      [
        [
          1.732050808,
          -0.577350269,
          -0.577350269,
          -0.577350269
        ]
      ],
      "除数下限 1e-8，完全同分时全部填零。"
    ],
    [
      "高分与同分",
      [
        [
          [
            5,
            3
          ],
          [
            1,
            1
          ]
        ]
      ],
      [
        [
          1,
          -1
        ],
        [
          0,
          0
        ]
      ],
      "除数下限 1e-8，完全同分时全部填零。"
    ],
    [
      "负奖励",
      [
        [
          [
            -3,
            -1
          ],
          [
            -4,
            -4
          ]
        ]
      ],
      [
        [
          -1,
          1
        ],
        [
          0,
          0
        ]
      ],
      "奖励可以为负，仍按组内相对位置计算。"
    ]
  ],
  "types": "mat"
}
