export default {
  "id": "alignment",
  "label": "配对计算得失",
  "file": "alignment.py",
  "goal": "before 和 after 按相同题号给出全对标记。输出改对数、改错数、两边都错的题数以及全对率差。",
  "inputs": [
    "before · 原分支 0/1 列表",
    "after · 后分支的同题列表"
  ],
  "output": "[改对, 改错, 都错, 后减前的全对率差]。",
  "hints": [
    "按位置组成题目对。",
    "净增题数等于改对减改错，仍要除以总题数。"
  ],
  "starter": "def solve(before, after):\n    # 按位置组成题目对。\n    raise NotImplementedError()",
  "ref": "def solve(before, after):\n    rows = list(zip(before, after))\n    g = rows.count((0,1))\n    l = rows.count((1,0))\n    return [g,l,rows.count((0,0)),(g-l)/len(rows)]",
  "cases": [
    [
      "净值掩盖了退步",
      [
        [
          0,
          1,
          0,
          1
        ],
        [
          1,
          0,
          0,
          1
        ]
      ],
      [
        1,
        1,
        1,
        0
      ],
      "两题发生方向相反的变化。"
    ],
    [
      "进步较多",
      [
        [
          0,
          0,
          1,
          0,
          1
        ],
        [
          1,
          1,
          1,
          0,
          0
        ]
      ],
      [
        2,
        1,
        1,
        0.2
      ],
      "总分母是 5。"
    ],
    [
      "全部退步",
      [
        [
          1,
          1
        ],
        [
          0,
          0
        ]
      ],
      [
        0,
        2,
        0,
        -1
      ],
      "比较次序是后减前。"
    ]
  ],
  "types": "bits bits"
}
