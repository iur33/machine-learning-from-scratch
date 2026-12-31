export default {
  "id": "gpt",
  "label": "沿重复编号累积嵌入梯度",
  "file": "gpt.py",
  "goal": "一条序列可能多次出现同一个词。把每次查表输出收到的梯度加回嵌入表中的对应行。",
  "inputs": [
    "ids　从 0 开始的词元编号。",
    "g　每个出现位置一行梯度。",
    "vocab　词表大小，至多 48。"
  ],
  "output": "词表大小行、特征宽度列的梯度表。未出现的行全为零。",
  "hints": [
    "分别创建每一行，不要让多行共享同一个列表。",
    "遍历位置，将对应的整行累加到其词元编号上。"
  ],
  "starter": "def solve(ids, g, vocab):\n    # 分别创建每一行，不要让多行共享同一个列表。\n    raise NotImplementedError()",
  "ref": "def solve(ids, g, vocab):\n    out = [[0]*len(g[0]) for _ in range(vocab)]\n    for idx, row in zip(ids, g):\n        for j, x in enumerate(row):\n            out[idx][j] += x\n    return out",
  "cases": [
    [
      "重复词",
      [
        [
          2,
          0,
          2
        ],
        [
          [
            1,
            2
          ],
          [
            3,
            0
          ],
          [
            -1,
            4
          ]
        ],
        4
      ],
      [
        [
          3,
          0
        ],
        [
          0,
          0
        ],
        [
          0,
          6
        ],
        [
          0,
          0
        ]
      ],
      "词 2 的两个梯度相加。"
    ],
    [
      "同词抵消",
      [
        [
          0,
          0
        ],
        [
          [
            3
          ],
          [
            -3
          ]
        ],
        1
      ],
      [
        [
          0
        ]
      ],
      "梯度带符号。"
    ],
    [
      "只有词尾出现",
      [
        [
          2
        ],
        [
          [
            5,
            3
          ]
        ],
        3
      ],
      [
        [
          0,
          0
        ],
        [
          0,
          0
        ],
        [
          5,
          3
        ]
      ],
      "检查未访问的行是否也被改写。"
    ]
  ],
  "types": "ids mat count"
}
