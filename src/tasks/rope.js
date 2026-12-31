export default {
  "id": "rope",
  "label": "旋转一个二维坐标对",
  "file": "rope.py",
  "goal": "把二维向量按指定步数逆时针旋转。角度以度数给出，允许负位置，使用 math.sin 和 math.cos 前先换到弧度。",
  "inputs": [
    "x　长度 2 的列表 [a,b]。",
    "m　有符号整数位置，绝对值至多 10000。",
    "degree　每步角度，介于 −360 和 360。"
  ],
  "output": "旋转后两个坐标的列表。",
  "hints": [
    "角度等于位置乘每步转角。",
    "乘 math.pi / 180 换为弧度，先保留两个原坐标。"
  ],
  "starter": "import math\n\ndef solve(x, m, degree):\n    # 角度等于位置乘每步转角。\n    raise NotImplementedError()",
  "ref": "import math\n\ndef solve(x, m, degree):\n    angle = m * degree * math.pi / 180\n    c, s = math.cos(angle), math.sin(angle)\n    a, b = x\n    return [a*c - b*s, a*s + b*c]",
  "cases": [
    [
      "直角",
      [
        [
          3,
          4
        ],
        1,
        90
      ],
      [
        -4,
        3
      ],
      "第一分量使用负的正弦项。"
    ],
    [
      "零位置",
      [
        [
          2,
          -3
        ],
        0,
        33
      ],
      [
        2,
        -3
      ],
      "角度为零时保持不动。"
    ],
    [
      "反向",
      [
        [
          0,
          1
        ],
        -2,
        45
      ],
      [
        1,
        0
      ],
      "顺时针转 90 度。"
    ],
    [
      "非直角",
      [
        [
          1,
          0
        ],
        2,
        15
      ],
      [
        0.8660254037844386,
        0.5
      ],
      "总角度为 30 度。"
    ]
  ],
  "types": "row i n"
}
