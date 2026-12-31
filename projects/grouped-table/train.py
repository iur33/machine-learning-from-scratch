"""在独立的合成表格上做 5 折交叉验证。只需 CPU，单线程。"""
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from dataset import rows


def pipelines():
    return {
        "linear":make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               LogisticRegression(C=1.,max_iter=500)),
        "product":make_pipeline(SimpleImputer(strategy="median"),
             PolynomialFeatures(degree=2,include_bias=False,interaction_only=True),
             StandardScaler(), LogisticRegression(C=1.,max_iter=500)),
        "tree":make_pipeline(SimpleImputer(strategy="median"),
             DecisionTreeClassifier(max_depth=4,min_samples_leaf=10,random_state=42))
    }


def experiment():
    data=rows()
    x=np.array([row[1:3] for row in data],dtype=np.float64)
    y=np.array([row[3] for row in data])
    groups=np.array([row[0] for row in data])
    report={"python":sys.version.split()[0],"sklearn":sklearn.__version__,
            "numpy":np.__version__,"threshold":.5,"folds":[],"metrics":{}}
    split=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=19)
    estimators=pipelines()
    oof={k:np.full(len(y),np.nan) for k in estimators}
    assignment=np.full(len(y),-1)
    for i,(tr,va) in enumerate(split.split(x,y,groups)):
        assert not set(groups[tr]) & set(groups[va])
        assert (assignment[va]==-1).all()
        assignment[va]=i
        med=np.nanmedian(x[tr],axis=0)
        report["folds"].append({"fold":i,"groups":len(set(groups[va])),
            "n":len(va),"positives":int(y[va].sum()),"training_medians":med.tolist()})
        for name,est in estimators.items():
            model=clone(est).fit(x[tr],y[tr])
            assert np.allclose(med,model.steps[0][1].statistics_)
            oof[name][va]=model.predict_proba(x[va])[:,1]
    assert (assignment>=0).all()
    for name,v in oof.items():
        assert np.isfinite(v).all()
        report["metrics"][name]=dict(accuracy=accuracy_score(y,v>=.5),
                f1=f1_score(y,v>=.5,zero_division=0),auc=roc_auc_score(y,v))
    report["assignment"]=assignment.tolist()
    report["target"]=y.tolist()
    report["oof"]={k:v.tolist() for k,v in oof.items()}
    return report


if __name__=="__main__":
    result=json.dumps(experiment(),ensure_ascii=False,allow_nan=False)
    if len(sys.argv)==1:
        print(result)
    else:
        with Path(sys.argv[1]).open("x",encoding="utf-8") as f:
            f.write(result+"\n")
