export default {
  "id": "cache",
  "label": "给缓存中的查询头分配键值头",
  "file": "cache.py",
  "goal": "给出按 KV 头存储的标量历史、新块和查询头数。沿时间轴加入新块，再给每个查询头找对应的历史。相邻查询头共用一个 KV 头。",
  "inputs": [
    "past、new　每行一个 KV 头，每列一个时间位置。",
    "hq　查询头数，是 KV 头数的整数倍，至多 32。"
  ],
  "output": "按查询头顺序返回完整的数值历史。实际存储时无须保留这份重复结果。",
  "hints": [
    "每行把旧历史和新输入拼接。",
    "每个 KV 头为 hq // len(past) 个相邻查询头服务。"
  ],
  "starter": "def solve(past, new, hq):\n    # 每行把旧历史和新输入拼接。\n    raise NotImplementedError()",
  "ref": "def solve(past, new, hq):\n    group = hq // len(past)\n    return [past[h//group] + new[h//group] for h in range(hq)]",
  "cases": [
    [
      "两组共享",
      [
        [
          [
            1,
            2
          ],
          [
            3,
            4
          ]
        ],
        [
          [
            5
          ],
          [
            6
          ]
        ],
        4
      ],
      [
        [
          1,
          2,
          5
        ],
        [
          1,
          2,
          5
        ],
        [
          3,
          4,
          6
        ],
        [
          3,
          4,
          6
        ]
      ],
      "给 0、1 号查询使用同一行。"
    ],
    [
      "多查询单 KV",
      [
        [
          [
            1
          ]
        ],
        [
          [
            2,
            3
          ]
        ],
        2
      ],
      [
        [
          1,
          2,
          3
        ],
        [
          1,
          2,
          3
        ]
      ],
      "每个查询使用同一份历史。"
    ],
    [
      "不共享",
      [
        [
          [
            2
          ],
          [
            4
          ]
        ],
        [
          [
            1
          ],
          [
            3
          ]
        ],
        2
      ],
      [
        [
          2,
          1
        ],
        [
          4,
          3
        ]
      ],
      "没有重复时保持原头顺序。"
    ]
  ],
  "types": "mat mat count"
}
