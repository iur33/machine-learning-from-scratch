export default {
  "id": "metric",
  "label": "阈值与 F1",
  "file": "metric.py",
  "goal": "输入二值标签 y、分数 scores 和阈值 t。大于等于阈值判正，返回 F1。没有真实或预测正例且分母为零时返回 0。",
  "inputs": [
    "y · 真实 0/1 标签",
    "scores · 每行对应一个分数",
    "t · 判正阈值"
  ],
  "output": "正类 F1 单个数值。",
  "hints": [
    "恰好等于阈值也判正。",
    "分母可用真实正类数加预测正类数，分子是两倍真正例。"
  ],
  "starter": "def solve(y, scores, t):\n    # 恰好等于阈值也判正。\n    raise NotImplementedError()",
  "ref": "def solve(y, scores, t):\n    pred = [s >= t for s in scores]\n    tp = sum(p*a for p,a in zip(pred,y))\n    return 2*tp/max(1,sum(y)+sum(pred))",
  "cases": [
    [
      "边界召回",
      [
        [
          1,
          1,
          0,
          0
        ],
        [
          0.9,
          0.4,
          0.7,
          0.3
        ],
        0.4
      ],
      0.8,
      "恰好等于阈值也判正。"
    ],
    [
      "没有正例",
      [
        [
          0,
          0
        ],
        [
          0.2,
          0.1
        ],
        0.5
      ],
      0,
      "分母可用真实正类数加预测正类数，分子是两倍真正例。"
    ],
    [
      "误报与漏报",
      [
        [
          1,
          0,
          1
        ],
        [
          0.3,
          0.5,
          0.6
        ],
        0.5
      ],
      0.5,
      "分母可用真实正类数加预测正类数，分子是两倍真正例。"
    ],
    [
      "全漏报",
      [
        [
          1,
          1
        ],
        [
          0,
          0
        ],
        0.1
      ],
      0,
      "没有正确预测的正例。"
    ]
  ],
  "types": "bits row n"
}
