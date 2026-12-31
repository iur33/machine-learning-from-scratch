"""仅重新核对已存的分组、填补统计和预测分数。Python 标准库，无需训练。"""
import json
from pathlib import Path
from statistics import median
import sys
from dataset import rows


def audit(path):
    report=json.loads(Path(path).read_text(encoding="utf-8"))
    x=rows()
    y=[z[-1] for z in x]
    assert y==report["target"]
    fold=report['assignment']
    assert len(fold)==len(x)==640 and set(fold)==set(range(5))
    assert len(set((r[0],k) for r,k in zip(x,fold)))==160
    assert report["threshold"] == .5
    for k,m in enumerate(report["folds"]):
        va=[r for r,i in zip(x,fold) if i==k]
        assert m["fold"]==k and len(va)==m["n"] and sum(t[-1] for t in va)==m["positives"]
        assert len({r[0] for r in va})==m["groups"]
        for j in (1,2):
            med=median(r[j] for r,i in zip(x,fold) if i!=k and r[j] is not None)
            assert abs(med-m["training_medians"][j-1])<1e-10
    assert set(report['oof'])=={'product','linear','tree'}
    for name,p in report['oof'].items():
        assert len(p)==len(x) and all(0<=s<=1 for s in p)
        ones=[v for v,t in zip(p,y) if t]
        zeros=[v for v,t in zip(p,y) if not t]
        tp=sum(v>=.5 for v in ones)
        fp=sum(v>=.5 for v in zeros)
        auc=sum((a>b)+.5*(a==b) for a in ones for b in zeros)/(len(zeros)*len(ones))
        metrics=dict(accuracy=(tp+len(zeros)-fp)/len(y),f1=2*tp/(tp+fp+len(ones)),auc=auc)
        for k,v in metrics.items():
            assert abs(v-report['metrics'][name][k])<1e-10
        print(name,metrics)
    print('Verified: 160 disjoint groups, 5 folds, training medians, 640 predictions per model.')


if __name__=='__main__':
    audit(sys.argv[1] if len(sys.argv)>1 else Path(__file__).with_name("oof.json"))
