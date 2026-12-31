export default {
  "id": "td",
  "label": "更新一个动作价值",
  "file": "td.py",
  "goal": "q 是当前动作价值，r 是奖励，future 是下一状态的候选动作价值列表。非空时使用最大值，空列表表示终止。返回一次 Q-Learning 更新后的数值。",
  "inputs": [
    "q · 旧动作价值",
    "r · 当前奖励",
    "future · 后继动作价值，可以是空列表",
    "gamma · 折扣，0 到 1",
    "lr · 更新率，0 到 1"
  ],
  "output": "更新后的单个动作价值。",
  "hints": [
    "先构造一步目标。",
    "只走目标与当前值之差的 lr 倍。"
  ],
  "starter": "def solve(q, r, future, gamma, lr):\n    # 先构造一步目标。\n    raise NotImplementedError()",
  "ref": "def solve(q, r, future, gamma, lr):\n    target = r + gamma*(max(future) if future else 0)\n    return q + lr*(target-q)",
  "cases": [
    [
      "后继最大值",
      [
        3,
        1,
        [
          2,
          5
        ],
        0.9,
        0.1
      ],
      3.25,
      "先构造一步目标。"
    ],
    [
      "真实终点",
      [
        3,
        1,
        [],
        0.9,
        0.1
      ],
      2.8,
      "只走目标与当前值之差的 lr 倍。"
    ],
    [
      "最佳动作仍为负",
      [
        0,
        0,
        [
          -5,
          -3
        ],
        0.5,
        1
      ],
      -1.5,
      "只走目标与当前值之差的 lr 倍。"
    ],
    [
      "更新率为零",
      [
        4,
        0,
        [
          1,
          5
        ],
        0.9,
        0
      ],
      4,
      "更新率控制移动的距离。"
    ]
  ],
  "types": "n n optionalrow rate rate"
}
