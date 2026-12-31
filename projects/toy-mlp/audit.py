"""只检查随书损失记录和早停逻辑，不加载 PyTorch，不重新训练。"""
import json
import math
from pathlib import Path
import sys


def audit(path):
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    rows, metrics, sizes = saved["history"], saved["metrics"], saved["n"]
    assert sizes == [97,181,223] and 1 <= len(rows) <= 120
    assert all(len(row)==2 and all(math.isfinite(x) and x>=0 for x in row) for row in rows)
    best = 0
    lowest = float("inf")
    for epoch, (_, loss) in enumerate(rows, 1):
        if loss < lowest:
            best, lowest = epoch, loss
        if epoch-best >= 25:
            assert epoch==len(rows), "超过早停轮仍继续训练"
    assert len(rows)==120 or len(rows)-best==25
    assert best==saved["best"] and abs(lowest-metrics["valid_loss"])<1e-6
    hits = []
    for name, n in zip(("valid","test"), sizes[1:]):
        correct = metrics[name+"_accuracy"]*n
        assert 0<=correct<=n and abs(round(correct)-correct)<1e-6
        assert 0<=metrics[name+"_loss"]<math.inf
        hits.append(round(correct))
    print(f"Epochs {len(rows)} / best {best} / minimum validation loss {lowest:.7f}")
    print(f"Reported accuracies correspond to {hits[0]}/{sizes[1]} and {hits[1]}/{sizes[2]}.")
    return len(rows), best, hits


if __name__=="__main__":
    audit(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name("report.json"))
