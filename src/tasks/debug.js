export default {
  "id": "debug",
  "label": "找出两条概率同时下滑的偏好对",
  "file": "debug.py",
  "goal": "输入参考策略和当前策略的两张 [题数, 2] 对数概率表。每行先优选再拒选。找出两列都严格下降，但优选减拒选的间隔严格增加的行，按从零开始的行号返回。",
  "inputs": [
    "ref · 参考的两列对数概率",
    "cur · 当前的两列对数概率"
  ],
  "output": "满足三个严格条件的所有行号，按升序排列。",
  "hints": [
    "先算每对两列各自的变化量。",
    "两列都负，且优选的变化大于拒选的变化。"
  ],
  "starter": "def solve(ref, cur):\n    # 先算每对两列各自的变化量。\n    raise NotImplementedError()",
  "ref": "def solve(ref, cur):\n    out = []\n    for i,(a,b) in enumerate(zip(ref,cur)):\n        good,bad = b[0]-a[0],b[1]-a[1]\n        if bad<good<0:\n            out.append(i)\n    return out",
  "cases": [
    [
      "有两行",
      [
        [
          [
            -1,
            -2
          ],
          [
            -3,
            -4
          ],
          [
            -2,
            -5
          ]
        ],
        [
          [
            -2,
            -5
          ],
          [
            -4,
            -5
          ],
          [
            -3,
            -7
          ]
        ]
      ],
      [
        0,
        2
      ],
      "中间一对等幅下降，不算严格增加。"
    ],
    [
      "优选不变",
      [
        [
          [
            -1,
            -2
          ]
        ],
        [
          [
            -1,
            -4
          ]
        ]
      ],
      [],
      "优选也要严格变小。"
    ],
    [
      "优选降更多",
      [
        [
          [
            -2,
            -4
          ]
        ],
        [
          [
            -6,
            -5
          ]
        ]
      ],
      [],
      "两项都下降仍不够。"
    ]
  ],
  "types": "mat mat"
}
