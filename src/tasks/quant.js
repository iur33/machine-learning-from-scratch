export default {
  "id": "quant",
  "label": "分块反量化",
  "file": "quant.py",
  "goal": "索引表按一维展平，每 size 项共用一个尺度，末块可不满。查码表并乘块尺度，返回还原值。不要把索引本身当成数值。",
  "inputs": [
    "codes · 非负码字编号列表",
    "table · 码表，长度 1 到 16",
    "scales · 每块一个非负尺度",
    "size · 块长，正整数"
  ],
  "output": "与 codes 等长的浮点列表。",
  "hints": [
    "一个块内共用相同的乘数。",
    "用元素位置整除块长得到块编号。"
  ],
  "starter": "def solve(codes, table, scales, size):\n    # 一个块内共用相同的乘数。\n    raise NotImplementedError()",
  "ref": "def solve(codes, table, scales, size):\n    return [table[c]*scales[i//size] for i,c in enumerate(codes)]",
  "cases": [
    [
      "末块不满",
      [
        [
          0,
          2,
          3
        ],
        [
          -1,
          -0.25,
          0,
          1
        ],
        [
          4,
          3
        ],
        2
      ],
      [
        -4,
        0,
        3
      ],
      "第 3 项使用第二个尺度。"
    ],
    [
      "非均匀码表",
      [
        [
          1,
          3,
          2,
          0
        ],
        [
          -1,
          -0.1,
          0.4,
          1
        ],
        [
          2,
          5
        ],
        2
      ],
      [
        -0.2,
        2,
        2,
        -5
      ],
      "先查表，再乘尺度。"
    ],
    [
      "全零块",
      [
        [
          3,
          2,
          3,
          1
        ],
        [
          -1,
          0,
          0.3,
          1
        ],
        [
          0,
          1
        ],
        3
      ],
      [
        0,
        0,
        0,
        0
      ],
      "尺度为 0 时整块重建为 0。"
    ]
  ],
  "types": "ids row row count"
}
