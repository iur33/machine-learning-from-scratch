export default {
  "id": "stability",
  "label": "比较三种平均",
  "file": "stability.py",
  "goal": "给出每条回答的逐词损失总和 sums、有效长度 lens 和固定长度上限 cap。返回每条先平均再等权、全批有效词等权、按回答数乘固定上限作分母的三项结果。",
  "inputs": [
    "sums · 每条回答的标量损失之和",
    "lens · 每条的正整数长度",
    "cap · 统一正上限，不小于任何长度"
  ],
  "output": "依次为 [逐回答, 逐词元, 固定分母]。",
  "hints": [
    "先确认每个数已经是总和，不要再乘一次长度。",
    "全批逐词平均要用全批损失和除以总有效长度。"
  ],
  "starter": "def solve(sums, lens, cap):\n    # 先确认每个数已经是总和，不要再乘一次长度。\n    raise NotImplementedError()",
  "ref": "def solve(sums, lens, cap):\n    n = len(sums)\n    return [sum(x/t for x,t in zip(sums,lens))/n,\n            sum(sums)/sum(lens), sum(sums)/(n*cap)]",
  "cases": [
    [
      "平均方向相反",
      [
        [
          2,
          -3
        ],
        [
          1,
          3
        ],
        4
      ],
      [
        0.5,
        -0.25,
        -0.125
      ],
      "第二条包含 3 个负贡献。"
    ],
    [
      "等长且到上限",
      [
        [
          2,
          6
        ],
        [
          2,
          2
        ],
        2
      ],
      [
        2,
        2,
        2
      ],
      "三种平均现在应该相同。"
    ],
    [
      "单条未到上限",
      [
        [
          3
        ],
        [
          2
        ],
        6
      ],
      [
        1.5,
        1.5,
        0.5
      ],
      "第三项的分母使用固定值。"
    ],
    [
      "同均值不同长度",
      [
        [
          1,
          5
        ],
        [
          1,
          5
        ],
        5
      ],
      [
        1,
        1,
        0.6
      ],
      "逐条平均在这个例子恰好相同。"
    ]
  ],
  "types": "row counts count"
}
