export default {
  "id": "mlp",
  "label": "验证损失的加权平均",
  "file": "mlp.py",
  "goal": "means 是各批的平均损失，sizes 是每批的样本个数。两列等长且均非空。返回整个验证集的平均损失，让最后一个不满批次的样本也只占一份权重。",
  "inputs": [
    "means · 每批的平均损失",
    "sizes · 相应的正整数样本数"
  ],
  "output": "整个验证集按样本平均的损失。",
  "hints": [
    "用每批均值乘该批大小还原总和。",
    "除以真实样本数总和。"
  ],
  "starter": "def solve(means, sizes):\n    # 用每批均值乘该批大小还原总和。\n    raise NotImplementedError()",
  "ref": "def solve(means, sizes):\n    return sum(m*s for m,s in zip(means,sizes))/sum(sizes)",
  "cases": [
    [
      "最后一批只有一条",
      [
        [
          1,
          2,
          6
        ],
        [
          4,
          4,
          1
        ]
      ],
      2,
      "用每批均值乘该批大小还原总和。"
    ],
    [
      "大小相差两倍",
      [
        [
          2,
          5
        ],
        [
          1,
          2
        ]
      ],
      4,
      "除以真实样本数总和。"
    ],
    [
      "单个批次",
      [
        [
          0.25
        ],
        [
          7
        ]
      ],
      0.25,
      "除以真实样本数总和。"
    ],
    [
      "等大批次",
      [
        [
          0,
          2,
          1
        ],
        [
          4,
          4,
          4
        ]
      ],
      1,
      "等大时应该退化成普通均值。"
    ]
  ],
  "types": "row counts"
}
