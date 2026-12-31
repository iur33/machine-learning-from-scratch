export default {
  "id": "evaluation",
  "label": "估计 pass@k",
  "file": "evaluation.py",
  "goal": "一题共生成 n 个候选，其中 c 个正确。不放回等概率抽 k 个，至少有一个正确的概率是多少？用逐步更新的乘积避免大阶乘。",
  "inputs": [
    "n · 候选总数，1 到 10000",
    "c · 正确个数，0 到 n",
    "k · 抽取数量，1 到 n"
  ],
  "output": "0 到 1 的实数，不是百分数。",
  "hints": [
    "先算连续抽到 k 个错误答案的概率，再用 1 减去。",
    "若错误数小于 k，则至少正确一次是必然事件。"
  ],
  "starter": "def solve(n, c, k):\n    # 先算连续抽到 k 个错误答案的概率，再用 1 减去。\n    raise NotImplementedError()",
  "ref": "def solve(n, c, k):\n    if k>n-c:\n        return 1.0\n    miss = 1.0\n    for i in range(k):\n        miss *= (n-c-i)/(n-i)\n    return 1-miss",
  "cases": [
    [
      "五选二",
      [
        5,
        2,
        2
      ],
      0.7,
      "连续两个错误的概率为 3/5 乘 2/4。"
    ],
    [
      "抽中必然",
      [
        5,
        4,
        2
      ],
      1,
      "只有 1 个错误。"
    ],
    [
      "完全失败",
      [
        8,
        0,
        3
      ],
      0,
      "没有正确候选。"
    ],
    [
      "恰有一个正确",
      [
        200,
        1,
        25
      ],
      0.125,
      "唯一正确项被选中的概率是 25/200。"
    ]
  ],
  "types": "count i count"
}
