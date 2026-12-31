"""从练习包根目录运行。单线程 CPU，固定数据划分和训练种子，使用参考模块。"""
import json
from pathlib import Path
import random
import sys
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from labs.solutions.mlp import network, epoch, fit


def observations(n,seed):
    rng=random.Random(seed)
    x,y=[],[]
    for _ in range(n):
        a,b=rng.uniform(-2,2),rng.uniform(-2,2)
        label=int(a*b>0)
        if rng.random()<.12:
            label=1-label
        x.append([a,b])
        y.append(label)
    return torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.long)


def run():
    torch.set_num_threads(1)
    torch.manual_seed(43)
    split=[observations(n,s) for n,s in [(97,1001),(181,1002),(223,1003)]]
    means=split[0][0].mean(0)
    scale=split[0][0].std(0,unbiased=False)
    train,valid,test=[TensorDataset((x-means)/scale,y) for x,y in split]
    train_loader=DataLoader(train,batch_size=16,shuffle=True,generator=torch.Generator().manual_seed(121))
    val_loader=DataLoader(valid,batch_size=32)
    model=network(2,64,2,0.)
    opt=torch.optim.AdamW(model.parameters(),lr=.02,weight_decay=.01)
    history,best=fit(model,train_loader,val_loader,opt,epochs=120,patience=25)
    vloss,vacc=epoch(model,val_loader)
    assert abs(vloss-min(r[1] for r in history))<1e-6
    test_loss,test_accuracy=epoch(model,DataLoader(test,batch_size=32))
    return dict(history=history, best=best,
                metrics=dict(valid_loss=vloss,valid_accuracy=vacc,test_loss=test_loss,
                             test_accuracy=test_accuracy),python=sys.version.split()[0],
                version=torch.__version__,device="cpu",n=[len(ds) for ds in (train,valid,test)])


if __name__=="__main__":
    report=json.dumps(run(),allow_nan=False)
    if len(sys.argv)==1:
        print(report)
    else:
        with Path(sys.argv[1]).open("x",encoding="utf-8") as f:
            f.write(report+"\n")
