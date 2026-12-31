export default {
  "id": "mask",
  "label": "构造可见矩阵",
  "file": "mask.py",
  "goal": "valid 是 0 和 1 组成的列表，1 表示有效词元。返回二维整数矩阵，行是查询、列是键。仅当两者都有效且没有看向未来时为 1。",
  "inputs": [
    "valid　每个位置是否有词，1 为有效，0 为填充。"
  ],
  "output": "返回 T 行 T 列的 0 或 1 整数表。",
  "hints": [
    "行是查询 i，列是键 j。先比较时间的先后。",
    "同时检查 i 和 j 的有效性。"
  ],
  "starter": "def solve(valid):\n    # 行是查询 i，列是键 j。先比较时间的先后。\n    raise NotImplementedError()",
  "ref": "def solve(valid):\n    return [[int(i>=j and a and b) for j,b in enumerate(valid)]\n            for i,a in enumerate(valid)]",
  "cases": [
    [
      "左填充",
      [
        [
          0,
          1,
          1
        ]
      ],
      [
        [
          0,
          0,
          0
        ],
        [
          0,
          1,
          0
        ],
        [
          0,
          1,
          1
        ]
      ],
      "行是查询 i，列是键 j。先比较时间的先后。"
    ],
    [
      "右填充",
      [
        [
          1,
          1,
          0
        ]
      ],
      [
        [
          1,
          0,
          0
        ],
        [
          1,
          1,
          0
        ],
        [
          0,
          0,
          0
        ]
      ],
      "同时检查 i 和 j 的有效性。"
    ],
    [
      "全空行",
      [
        [
          0,
          0
        ]
      ],
      [
        [
          0,
          0
        ],
        [
          0,
          0
        ]
      ],
      "同时检查 i 和 j 的有效性。"
    ],
    [
      "中间空位",
      [
        [
          1,
          0,
          1
        ]
      ],
      [
        [
          1,
          0,
          0
        ],
        [
          0,
          0,
          0
        ],
        [
          1,
          0,
          1
        ]
      ],
      "空行空列都要清零。"
    ]
  ],
  "types": "bits"
}
