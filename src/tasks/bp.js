export default {
  "id": "bp",
  "label": "两层网络对输入的梯度",
  "file": "bp.py",
  "goal": "一个标量 x 先变成 u_i = w_i x + b_i，再过 ReLU。输出是所有 v_i ReLU(u_i) 的和，损失为输出与标量目标 y 的差的平方的一半。返回对 x 的导数。零点取 ReLU 导数 0。",
  "inputs": [
    "x · 标量输入",
    "w · 各隐藏单元的输入权重",
    "b · 隐层偏置",
    "v · 输出层权重，与 w、b 等长",
    "y · 目标值"
  ],
  "output": "标量 dL/dx。",
  "hints": [
    "先存下每个隐藏单元激活前的值。",
    "只让正通路回传。把各条路径的贡献相加，最后乘预测误差。"
  ],
  "starter": "def solve(x, w, b, v, y):\n    # 先存下每个隐藏单元激活前的值。\n    raise NotImplementedError()",
  "ref": "def solve(x, w, b, v, y):\n    z = [a*x+c for a,c in zip(w,b)]\n    pred = sum(t*max(u,0) for t,u in zip(v,z))\n    return (pred-y)*sum(a*t for a,t,u in zip(w,v,z) if u>0)",
  "cases": [
    [
      "两支汇合",
      [
        2,
        [
          1,
          -1
        ],
        [
          0,
          3
        ],
        [
          2,
          3
        ],
        6
      ],
      -1,
      "两个激活为 2 和 1，输出 7，局部斜率合计 −1。"
    ],
    [
      "关闭一支",
      [
        1,
        [
          2,
          -1
        ],
        [
          0,
          -1
        ],
        [
          3,
          100
        ],
        4
      ],
      12,
      "第二条路径应被 ReLU 截掉。"
    ],
    [
      "恰好为零",
      [
        0,
        [
          2
        ],
        [
          0
        ],
        [
          3
        ],
        1
      ],
      0,
      "这里采用零点导数为 0 的约定。"
    ],
    [
      "非零偏置",
      [
        -2,
        [
          -2,
          1
        ],
        [
          1,
          0
        ],
        [
          -1,
          1
        ],
        -3
      ],
      -4,
      "先算带偏置的中间量，输出为 −5。"
    ]
  ],
  "types": "n row row row n"
}
