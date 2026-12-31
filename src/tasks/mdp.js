export default {
  "id": "mdp",
  "label": "多回合折扣回报",
  "file": "mdp.py",
  "goal": "r 是奖励列表，done 中的 1 表示执行该步后真正终止，gamma 为折扣。按时间顺序返回每步的回报，最后一段的后继价值取 0。",
  "inputs": [
    "r · 各次行动后的奖励",
    "done · 每一步结束时的终止标记，0 或 1",
    "gamma · 从 0 到 1 的折扣"
  ],
  "output": "每步的回报，顺序与输入相同。",
  "hints": [
    "倒着走，只需存一个后继回报。",
    "终止时保留当步奖励，丢弃后继。"
  ],
  "starter": "def solve(r, done, gamma):\n    # 倒着走，只需存一个后继回报。\n    raise NotImplementedError()",
  "ref": "def solve(r, done, gamma):\n    g, ans = 0, []\n    for i in range(len(r)-1,-1,-1):\n        g = r[i] + gamma*(1-done[i])*g\n        ans.append(g)\n    return ans[::-1]",
  "cases": [
    [
      "两段回合",
      [
        [
          -1,
          4,
          0,
          0,
          4
        ],
        [
          0,
          1,
          0,
          0,
          1
        ],
        0.5
      ],
      [
        1,
        4,
        1,
        2,
        4
      ],
      "倒着走，只需存一个后继回报。"
    ],
    [
      "只看眼前",
      [
        [
          1,
          2
        ],
        [
          0,
          1
        ],
        0
      ],
      [
        1,
        2
      ],
      "终止时保留当步奖励，丢弃后继。"
    ],
    [
      "不折扣且中间终止",
      [
        [
          1,
          2,
          3
        ],
        [
          1,
          0,
          1
        ],
        1
      ],
      [
        1,
        5,
        3
      ],
      "终止时保留当步奖励，丢弃后继。"
    ],
    [
      "检查后答对",
      [
        [
          -0.5,
          3
        ],
        [
          0,
          1
        ],
        0.9
      ],
      [
        2.2,
        3
      ],
      "第一步的检查花费是负数。"
    ]
  ],
  "types": "row bits rate"
}
