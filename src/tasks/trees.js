export default {
  "id": "trees",
  "label": "计算一个切点的收益",
  "file": "trees.py",
  "goal": "给定特征 x、二元标签 y 与切点 c，按 x≤c 和 x>c 分左右子节点，返回父节点基尼不纯度减按样本数加权的子节点不纯度。空子节点时约定返回 0。",
  "inputs": [
    "x · 一列特征",
    "y · 等长二元标签",
    "c · 切点"
  ],
  "output": "基尼不纯度的下降量。",
  "hints": [
    "一个正类占比 p 的节点不纯度为 2p(1−p)。",
    "子节点按样本数占比加权。"
  ],
  "starter": "def solve(x, y, c):\n    # 一个正类占比 p 的节点不纯度为 2p(1−p)。\n    raise NotImplementedError()",
  "ref": "def solve(x, y, c):\n    def imp(a):\n        p = sum(a)/len(a)\n        return 2*p*(1-p)\n    l = [b for a,b in zip(x,y) if a<=c]\n    r = [b for a,b in zip(x,y) if a>c]\n    if not l or not r:\n        return 0\n    return imp(y)-(len(l)*imp(l)+len(r)*imp(r))/len(y)",
  "cases": [
    [
      "纯叶",
      [
        [
          1,
          2,
          3,
          4
        ],
        [
          0,
          0,
          1,
          1
        ],
        2
      ],
      0.5,
      "每个子节点只有一种类别。"
    ],
    [
      "不等大小",
      [
        [
          1,
          2,
          3,
          4,
          5
        ],
        [
          0,
          0,
          1,
          0,
          1
        ],
        2.5
      ],
      0.21333333333333332,
      "左节点 2 个，右节点 3 个。"
    ],
    [
      "没有有效切分",
      [
        [
          3,
          3
        ],
        [
          0,
          1
        ],
        1
      ],
      0,
      "按约定空节点不带来收益。"
    ],
    [
      "相同特征不可拆开",
      [
        [
          1,
          1,
          2,
          2
        ],
        [
          0,
          1,
          0,
          1
        ],
        1
      ],
      0,
      "两边的正类比例都没有改变。"
    ]
  ],
  "types": "row bits n"
}
