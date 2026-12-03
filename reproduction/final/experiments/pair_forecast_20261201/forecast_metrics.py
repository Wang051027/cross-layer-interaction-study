"""按预定指标分别计算方向、带符号得分误差及模型间重复数。"""
from collections import defaultdict

import numpy as np

from develop import ANCHOR, ROLES
from routes import ARMS

EPS = 1e-9


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def relation(pair):
    a, b = np.asarray(pair).T
    return np.where(np.minimum(abs(a), abs(b)) <= EPS, 0, np.where(np.sign(a) == np.sign(b), 1, -1))


def classification(truth, pred):
    same, opposite = truth == 1, truth == -1
    n_same, n_opp = int(same.sum()), int(opposite.sum())
    hits_same, hits_opp = int(np.sum(same & (pred == 1))), int(np.sum(opposite & (pred == -1)))
    return dict(n=len(truth), same=n_same, opposite=n_opp, zero=len(truth)-n_same-n_opp,
                correct_same=hits_same, correct_opposite=hits_opp, predicted_zero=int(np.sum(pred == 0)),
                balanced=(hits_same/n_same + hits_opp/n_opp)/2 if n_same and n_opp else None)


def regression(truth, pred):
    remaining = np.abs(truth) > EPS
    scale = rms(truth)
    error = rms(pred-truth)
    return dict(actual_rms=scale, rmse=error, nrmse=error/scale if scale > 0 else None,
                mae=float(np.mean(np.abs(pred-truth))), bias=float(np.mean(pred-truth)),
                correct_sign=int(np.sum(remaining & (np.sign(truth) == np.sign(pred)) & (abs(pred) > EPS))),
                nonzero=int(remaining.sum()))


def development_controls(rows, keys, metadata):
    groups = defaultdict(list)
    for r in rows:
        key = int(r["seed"]), ROLES.index(r["role"]), int(r["recipient"]), int(r["donor"]), int(r["mask"])
        groups[key].append(r)
    if len(groups) != 144 or any(len(cell) != 6 for cell in groups.values()):
        raise ValueError("Incomplete development reference groups")
    majority, averages = [], []
    for (seed,_,_,mask,role), (recipient,donor,_,_) in zip(keys,metadata):
        cell = groups[seed,role,recipient,donor,mask]
        votes = [int(r["relation"]) for r in cell]
        majority.append(1 if votes.count(1) >= votes.count(-1) else -1)
        averages.append([np.mean([float(r[name]) for r in cell]) for name in ("y","dh","dk")])
    return np.array(majority), np.array(averages)


class Readings:
    def __init__(self, archive):
        self.values = {name:archive["values"][:,i] for i,name in enumerate(ARMS)}

    def contrast(self, arm, reference=None):
        value = self.values[arm]
        return value if reference is None else value-self.values[reference]


PRIMARY = (("y","base",None), ("dh","h","base"), ("dk","hk","h"))


def model_tests(indices, keys, pred, obs, majority, means, group, strength):
    """先在每个模型内等权平均两对，再在另外五模型间等权。"""
    model_rows = []
    outcomes = ("direction","dh","dk")
    for seed in sorted(set(keys[:,0])):
        per_role = defaultdict(list)
        for role in (0,1):
            chosen = indices & (keys[:,0] == seed) & (keys[:,4] == role)
            if not chosen.any():
                raise ValueError("No held records for model and role")
            truth = relation(obs.values["base"][chosen,2:4])
            votes = [relation(pred.values[m][chosen,2:4]) for m in ("free16","fixed16")] + [majority[chosen]]
            per_role["direction"].append([classification(truth,v)["balanced"] for v in votes])
            for j,(name,arm,ref) in enumerate(PRIMARY[1:],1):
                y = obs.contrast(arm,ref)[chosen,0]
                guesses = [pred.contrast(arm,ref)[chosen,0], np.zeros_like(y), means[chosen,j]]
                per_role[name].append([regression(y,v)["nrmse"] for v in guesses])
        for name in outcomes:
            available = all(v is not None for row in per_role[name] for v in row)
            values = np.mean(per_role[name],axis=0).tolist() if available else [None]*3
            a,b,c = values
            win = available and (a > max(b,c) if name=="direction" else a < min(b,c))
            model_rows.append(dict(group=group,strength=strength,seed=int(seed),test=name,method=a,
                                   control1=b,control2=c,estimable=int(available),beats_both=int(win)))
    replication = []
    for name in outcomes:
        sample = [r for r in model_rows if r["seed"] != ANCHOR and r["test"] == name and r["estimable"]]
        wins = sum(r["beats_both"] for r in sample)
        average = [np.mean([r[key] for r in sample]).item() if sample else None
                   for key in ("method","control1","control2")]
        a,b,c = average
        passes = bool(sample) and (a > max(b,c) if name=="direction" else a < min(b,c)) and wins >= 4
        replication.append(dict(group=group,strength=strength,test=name,estimable=len(sample),wins=wins,
                                method=a,control1=b,control2=c,passes=int(passes)))
    return model_rows, replication
