export default {
  "id": "gae",
  "label": "倒序递推优势",
  "file": "gae.py",
  "goal": "delta 已给出每一步的时序差分误差，cut 中的 1 表示此步结束后切断递推。gamma 和 lam 分别为折扣与 GAE 系数。按正序返回所有未标准化优势。",
  "inputs": [
    "delta · 每步的 TD 残差",
    "cut · 每步结束时是否停止向后跨越，0 或 1",
    "gamma · 折扣",
    "lam · GAE 系数"
  ],
  "output": "与输入等长的优势列表。",
  "hints": [
    "从最后一个残差向前递推。",
    "cut 为 1 时只保留自己的残差。"
  ],
  "starter": "def solve(delta, cut, gamma, lam):\n    # 从最后一个残差向前递推。\n    raise NotImplementedError()",
  "ref": "def solve(delta, cut, gamma, lam):\n    a, out = 0, []\n    for i in range(len(delta)-1,-1,-1):\n        a = delta[i]+gamma*lam*(1-cut[i])*a\n        out.append(a)\n    return out[::-1]",
  "cases": [
    [
      "部分保留后续",
      [
        [
          0.9,
          -0.1,
          1
        ],
        [
          0,
          0,
          1
        ],
        0.9,
        0.5
      ],
      [
        1.0575,
        0.35,
        1
      ],
      "从最后一个残差向前递推。"
    ],
    [
      "两次结束",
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
        1,
        1
      ],
      [
        1,
        5,
        3
      ],
      "cut 为 1 时只保留自己的残差。"
    ],
    [
      "仅一步残差",
      [
        [
          1,
          -2
        ],
        [
          0,
          1
        ],
        0.9,
        0
      ],
      [
        1,
        -2
      ],
      "cut 为 1 时只保留自己的残差。"
    ],
    [
      "检查后答对",
      [
        [
          0.3,
          1
        ],
        [
          0,
          1
        ],
        0.9,
        0.5
      ],
      [
        0.75,
        1
      ],
      "残差的传递系数是 0.45。"
    ]
  ],
  "types": "row bits rate rate"
}
