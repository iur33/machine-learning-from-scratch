export default {
  "id": "minigpt",
  "label": "切出语言模型训练窗口",
  "file": "minigpt.py",
  "goal": "给一条词元流，按固定步长切完整窗口，每段输入长度为 t，目标比输入向后移一格。尾巴不够 t+1 项时丢弃。",
  "inputs": [
    "ids　非负整数序列。",
    "t、stride　正整数，分别是输入宽度和窗口步长。"
  ],
  "output": "返回 [所有输入窗口, 所有目标窗口]。没有完整窗口就返回 [[],[]]。",
  "hints": [
    "最后一个输入也要有下一个真实词。",
    "输入从 i 开始，目标从 i+1 开始，两者长度相同。"
  ],
  "starter": "def solve(ids, t, stride):\n    # 最后一个输入也要有下一个真实词。\n    raise NotImplementedError()",
  "ref": "def solve(ids, t, stride):\n    xs, ys = [], []\n    for i in range(0,len(ids)-t,stride):\n        xs.append(ids[i:i+t])\n        ys.append(ids[i+1:i+t+1])\n    return [xs, ys]",
  "cases": [
    [
      "连续窗口",
      [
        [
          0,
          1,
          2,
          3,
          4
        ],
        2,
        2
      ],
      [
        [
          [
            0,
            1
          ],
          [
            2,
            3
          ]
        ],
        [
          [
            1,
            2
          ],
          [
            3,
            4
          ]
        ]
      ],
      "后面仍需要一个目标。"
    ],
    [
      "恰少一项",
      [
        [
          1,
          2
        ],
        2,
        1
      ],
      [
        [],
        []
      ],
      "长度相同仍少一个标签。"
    ],
    [
      "重叠",
      [
        [
          4,
          5,
          6,
          7
        ],
        2,
        1
      ],
      [
        [
          [
            4,
            5
          ],
          [
            5,
            6
          ]
        ],
        [
          [
            5,
            6
          ],
          [
            6,
            7
          ]
        ]
      ],
      "滑动步长独立于窗口大小。"
    ]
  ],
  "types": "ids count count"
}
