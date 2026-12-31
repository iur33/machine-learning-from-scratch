export default {
  "id": "tokenizer",
  "label": "执行一条不重叠合并规则",
  "file": "tokenizer.py",
  "goal": "给定整数词元序列、相邻编号对和新编号。按原序列从左到右替换，刚合成的编号不再参与本轮匹配。",
  "inputs": [
    "seq　非负整数序列。",
    "pair　恰好两个非负整数。",
    "code　非负整数，表示生成的新词元。"
  ],
  "output": "合并后的整数列表，保留未匹配符号的相对顺序。",
  "hints": [
    "逐项读取，只有当还能读下一项时才比较编号对。",
    "成功合并前进两格，未匹配前进一格。"
  ],
  "starter": "def solve(seq, pair, code):\n    # 逐项读取，只有当还能读下一项时才比较编号对。\n    raise NotImplementedError()",
  "ref": "def solve(seq, pair, code):\n    result = []\n    i = 0\n    while i < len(seq):\n        if seq[i:i+2] == pair:\n            result.append(code)\n            i += 2\n        else:\n            result.append(seq[i])\n            i += 1\n    return result",
  "cases": [
    [
      "相邻出现",
      [
        [
          1,
          2,
          1,
          2
        ],
        [
          1,
          2
        ],
        4
      ],
      [
        4,
        4
      ],
      "两次替换互不重叠。"
    ],
    [
      "重叠对",
      [
        [
          1,
          1,
          1
        ],
        [
          1,
          1
        ],
        9
      ],
      [
        9,
        1
      ],
      "从最左边开始，第三项保留。"
    ],
    [
      "单个符号",
      [
        [
          4
        ],
        [
          4,
          5
        ],
        6
      ],
      [
        4
      ],
      "不能越界读取下一项。"
    ],
    [
      "不能再合并",
      [
        [
          1,
          2,
          2
        ],
        [
          1,
          2
        ],
        1
      ],
      [
        1,
        2
      ],
      "本轮不扫描刚写入的新编号。"
    ]
  ],
  "types": "ids ids i"
}
