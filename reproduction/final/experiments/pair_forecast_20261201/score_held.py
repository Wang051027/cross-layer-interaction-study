"""将封存预测与独立八态实测按案例配对，汇总方向、阻断及跨模型判据。"""
import argparse
from pathlib import Path

import numpy as np

from develop import HERE, ROLES, ANCHOR, checksums, js, label, put, verify, write_csv, sha
from experiment import read_csv
from forecast_metrics import (EPS, PRIMARY, Readings, classification, development_controls,
                              model_tests, regression, relation, rms)
from routes import ARMS, FIELDS, SITE_ARMS


def checked_data(run):
    selection = js(run/"selection_seal.json")
    prediction = js(run/"prediction_seal.json")
    measurement = js(run/"measurement_seal.json")
    verify(run, selection["files"])
    verify(run, {**prediction["files"],"selection_seal.json":prediction["selection"]})
    verify(HERE,prediction["code"])
    verify(run, {**measurement["files"],"prediction_seal.json":measurement["predictions"]})
    sets = []
    for file in ("predictions.npz","measurements.npz"):
        with np.load(run/file,allow_pickle=False) as archive:
            sets.append({k:archive[k] for k in archive.files})
    pred, obs = sets
    for k in ("keys","metadata","arms","fields","positions"):
        np.testing.assert_array_equal(pred[k],obs[k])
    np.testing.assert_array_equal(obs["arms"],ARMS)
    np.testing.assert_array_equal(obs["fields"],FIELDS)
    keys = obs["keys"]
    if keys.shape != (1728,5) or len(np.unique(keys,axis=0)) != len(keys):
        raise ValueError("Missing or repeated held records")
    for a in sets:
        for i,arm in enumerate(ARMS):
            expected = keys[:,0] == ANCHOR if arm.startswith("natural_") else np.ones(len(keys),bool)
            if not np.all(np.isfinite(a["values"][expected,i])) or not np.all(np.isnan(a["values"][~expected,i])):
                raise ArithmeticError("Missing or unexpected observations: "+arm)
    # 端点减三阶等于七个已知角的二阶外推。两条独立计算在所有干预上都应相同。
    def low_order(data):
        return data["values"][:,:,1]-data["values"][:,:,0]
    delta = float(np.nanmax(abs(low_order(pred)-low_order(obs))))
    np.testing.assert_allclose(low_order(pred),low_order(obs),rtol=0,atol=1e-9,equal_nan=True)
    np.testing.assert_array_equal(pred["gate_bits"] & 127, obs["gate_bits"] & 127)
    return pred,obs,delta


def gate_table(positions, pb, ob, info_rows):
    rows = []
    for i, info in enumerate(info_rows):
        for group, name in enumerate(SITE_ARMS):
            for rank,(ch,y,x) in enumerate(positions[i,group]):
                if ch < 0:
                    continue
                p0,ph = map(int,pb[i,group,rank])
                o0,oh = map(int,ob[i,group,rank])
                rows.append(dict(**info,list=name,rank=rank+1,channel=int(ch),row=int(y),col=int(x),
                                 pred_base_bits=p0,pred_h_bits=ph,actual_base_bits=o0,actual_h_bits=oh,
                                 pred_flip_abc=(ph>>7)-(p0>>7),actual_flip_abc=(oh>>7)-(o0>>7)))
    return rows


def main(run):
    pa,oa,low_gap = checked_data(run)
    p,o = Readings(pa),Readings(oa)
    keys,md = oa["keys"],oa["metadata"]
    selection = js(run/"selection.json")
    majority, means = development_controls(read_csv(run/"development_cases.csv"), keys, md)
    info = [dict(seed=int(s),strength=pc/100,case=int(c),mask=int(mask),role=ROLES[role],
                 pair=label(selection[str(s)][ROLES[role]]["pair"]),recipient=int(r),donor=int(d),
                 size=int(sz),angle=int(ang))
            for (s,pc,c,mask,role),(r,d,sz,ang) in zip(keys,md)]
    base = o.values["base"]
    target = relation(base[:,2:4])
    directions = {"seven_free16":relation(p.values["free16"][:,2:4]),
                  "seven_fixed16":relation(p.values["fixed16"][:,2:4]),"dev_majority":majority,
                  "seven_all32":relation(p.values["base"][:,2:4]),
                  "eight_free16":relation(o.values["free16"][:,2:4]),
                  "eight_fixed16":relation(o.values["fixed16"][:,2:4])}
    cases = []
    for i,row in enumerate(info):
        case = dict(**row, actual_relation=int(target[i]), **{m:int(v[i]) for m,v in directions.items()})
        for prefix,reading,arm in (("actual",o,"base"),("seven",p,"free16")):
            for j,k in enumerate(FIELDS[:4]):
                case[prefix+"_"+k] = reading.values[arm][i,j]
        case["seven_all32_y"] = p.values["base"][i,0]
        case["seven_all32_endpoint"] = p.values["base"][i,1]
        for name,arm,ref in (("dh","h","base"),("dk","hk","h"),("two_sites","site12","h")):
            for prefix,reading in (("actual",o),("seven",p)):
                value = reading.values[arm][i]-reading.values[ref][i]
                for k,val in zip(("y","endpoint","pair","other30"),(value[0],value[1],sum(value[2:4]),value[4])):
                    case[name+"_"+prefix+"_"+k] = val
        cases.append(case)

    site_rows = gate_table(oa["positions"],pa["gate_bits"],oa["gate_bits"],info)
    counts = {name:[] for name in ("directions","output_errors","interventions","restorations","gates","unlocked",
                                   "factor_cells","model_scores","replication")}
    factors = sorted(set(map(tuple,md[:,2:])))
    if len(factors) != 6:
        raise ValueError("Expected six held size-angle cells")
    interventions = (("h","base"),("hk","h"),("random_k1","h"),("random_k2","h"),
                     ("site1","h"),("site2","h"),("site12","h"),("random_sites1","h"),("random_sites2","h"))
    for pc in (100,50):
        strength = pc/100
        all_records = keys[:,1] == pc
        for factor in [None]+factors:
            keep = all_records if factor is None else all_records & np.any(md[:,2:] != factor,axis=1)
            group = "all" if factor is None else "omit_%d_%d"%factor
            models, verdict = model_tests(keep,keys,p,o,majority,means,group,strength)
            counts["model_scores"].extend(models)
            counts["replication"].extend(verdict)
        for seed in sorted(set(keys[:,0])):
            for role in (0,1):
                spec = selection[str(seed)][ROLES[role]]
                meta = dict(seed=int(seed),strength=strength,role=ROLES[role],pair=label(spec["pair"]))
                take = all_records & (keys[:,0] == seed) & (keys[:,4] == role)
                if take.sum() != 72:
                    raise ValueError(meta)
                for subset in ("all","both_over_0.001"):
                    subset_mask = take if subset == "all" else take & (np.min(abs(base[:,2:4]),axis=1) >= .001)
                    for name,v in directions.items():
                        counts["directions"].append(dict(**meta,subset=subset,method=name,
                            **classification(target[subset_mask],v[subset_mask])))
                for j,(task,arm,ref) in enumerate(PRIMARY):
                    truth = o.contrast(arm,ref)[take]
                    guesses = {"seven_all32":p.contrast(arm,ref)[take], "zero":None, "dev_mean":None}
                    if task=="y":
                        guesses.update(seven_fixed16=p.values["fixed16"][take],seven_free16=p.values["free16"][take])
                    for method,raw in guesses.items():
                        if raw is None:
                            guess = np.zeros(len(truth)) if method == "zero" else means[take,j]
                            endpoint = None
                        else:
                            guess,endpoint = raw[:,0],raw[:,1]
                        counts["output_errors"].append(dict(**meta,task=task,method=method,**regression(truth[:,0],guess),
                            endpoint_actual_rms=rms(truth[:,1]),
                            endpoint_rmse=rms(endpoint-truth[:,1]) if endpoint is not None else None,
                            a_rmse=rms(raw[:,2]-truth[:,2]) if raw is not None else None,
                            b_rmse=rms(raw[:,3]-truth[:,3]) if raw is not None else None))
                for arm,ref in interventions:
                    truth = o.contrast(arm,ref)[take]
                    pred = p.contrast(arm,ref)[take]
                    counts["interventions"].append(dict(**meta,arm=arm,reference=ref,
                        **regression(truth[:,0],pred[:,0]),endpoint_actual_rms=rms(truth[:,1]),
                        endpoint_rmse=rms(pred[:,1]-truth[:,1]),pair_actual_rms=rms(truth[:,2:4].sum(1)),
                        other30_actual_rms=rms(truth[:,4]),pair_rmse=rms((pred[:,2:4]-truth[:,2:4]).sum(1)),
                        other30_rmse=rms(pred[:,4]-truth[:,4])))
                original = target[take]
                post = relation(o.values["h"][take,2:4])
                flips = original*post == -1
                for arm in ("hk","random_k1","random_k2","site12","random_sites1","random_sites2"):
                    back = relation(o.values[arm][take,2:4])
                    counts["restorations"].append(dict(**meta,arm=arm,h_flips=int(flips.sum()),
                        restored=int(np.sum(flips & (back == original))),new_flips=int(np.sum((post==original)&(back*original==-1)))))
                for g, listname in enumerate(SITE_ARMS):
                    sites = oa["positions"][take,g,:,0] >= 0
                    pb = pa["gate_bits"][take,g][sites] >> 7
                    ob = oa["gate_bits"][take,g][sites] >> 7
                    predicted,actual = pb[:,1]-pb[:,0],ob[:,1]-ob[:,0]
                    counts["gates"].append(dict(**meta,list=listname,sites=int(sites.sum()),
                        pred_open=int(np.sum(predicted==1)),true_open=int(np.sum(actual==1)),
                        hit_open=int(np.sum((predicted==1)&(actual==1))),pred_close=int(np.sum(predicted==-1)),
                        true_close=int(np.sum(actual==-1)),hit_close=int(np.sum((predicted==-1)&(actual==-1))),
                        all_state_correct=int(np.sum(predicted==actual))))
                if seed==ANCHOR:
                    for mode,B,H,K in (("locked","base","h","hk"),("unlocked","natural_base","natural_h","natural_hk")):
                        orig,h,k = [relation(o.values[name][take,2:4]) for name in (B,H,K)]
                        flip = orig*h == -1
                        dh,dk = o.contrast(H,B)[take],o.contrast(K,H)[take]
                        counts["unlocked"].append(dict(**meta,background=mode,same=int(sum(orig==1)),
                            base_relation_vs_locked=int(sum(orig*original==-1)),h_flips=int(sum(flip)),
                            hk_restored=int(sum(flip & (k==orig))),hk_extra=int(sum((h==orig)&(k*orig==-1))),
                            h_rms=rms(dh[:,0]),k_rms=rms(dk[:,0]),h_endpoint_rms=rms(dh[:,1]),
                            k_endpoint_rms=rms(dk[:,1]),h_error_ratio=regression(dh[:,0],p.contrast(H,B)[take,0])["nrmse"],
                            k_error_ratio=regression(dk[:,0],p.contrast(K,H)[take,0])["nrmse"]))
                for size,angle in factors:
                    cell = take & (md[:,2]==size) & (md[:,3]==angle)
                    result = dict(**meta,size=int(size),angle=int(angle),
                                  **classification(target[cell],directions["seven_free16"][cell]))
                    for name,arm,ref in PRIMARY[1:]:
                        result[name+"_nrmse"] = regression(o.contrast(arm,ref)[cell,0],p.contrast(arm,ref)[cell,0])["nrmse"]
                    counts["factor_cells"].append(result)
    all_tables = dict(**counts,case_scores=cases,gate_coordinates=site_rows)
    for name,data in all_tables.items():
        write_csv(run/(name+".csv"),data)
    put(run/"score_checks.json",dict(status="PASS",cases=len(cases),coordinates=len(site_rows),
        lower_seven_gate_bits_equal=True,low_order_max_abs=low_gap,measurement=sha(run/"measurement_seal.json"),
        code=checksums(HERE,("score_held.py","forecast_metrics.py")),files=checksums(run,[n+".csv" for n in all_tables])))
    print(f"Scored {len(cases)} predictions, {len(site_rows)} coordinates and {len(all_tables)} tables.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    main(parser.parse_args().run.resolve())
