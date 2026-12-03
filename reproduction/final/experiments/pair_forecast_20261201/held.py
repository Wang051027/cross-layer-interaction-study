"""先封存全体留出预测，再单独运行真实端点和预选位置的干预。"""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from develop import ANCHOR, HERE, ROLES, Inputs, checksums, js, label, meta, put, sha, stamp, verify
from experiment import read_csv
from paths import LockedBlock, PairStates
from routes import ARMS, FIELDS, measures, without_locks

CODE = ("DESIGN.md", "develop.py", "held.py", "routes.py")


def forecasts(inputs, seed):
    rule, gates = inputs.rule, inputs.gates
    net = inputs.model(seed)
    split = inputs.split["test"]
    bank = rule.source_bank(net, inputs.panel, split, inputs.device)
    fit = js(inputs.reference/f"fit/{seed}.json")
    generate = rule.mixed_sources
    allowed = set(rule.LOW)
    def low_only(recipient, donor, masks, strength):
        masks = tuple(masks)
        if not set(masks) <= allowed:
            raise ValueError(f"True triple requested during prediction: {masks}")
        return generate(recipient, donor, masks, strength)

    # 旧的 64 点是从低阶预测产生的。重新计算，逐点对齐两轮所用背景。
    with np.load(inputs.previous/"forecast_sites.npz", allow_pickle=False) as old:
        saved = {tuple(k):v[0] for k,v in zip(old["keys"],old["sites"]) if k[0] == seed}
    with patch.object(rule,"mixed_sources",low_only):
        for strength in (1.,.5):
            for case in split:
                r,d = map(int,inputs.panel["pairs"][case])
                classes = tuple(map(int,inputs.panel["labels"][[r,d]]))
                _, predicted, empty, _, _ = gates.forecast(net,bank[r],bank[d],classes,strength,fit)
                sites = gates.point_lists(net,predicted,empty,classes,seed,strength,case)[:,0]
                low = net.block2(rule.mixed_sources(bank[r],bank[d],rule.LOW,strength))
                for i,triple in enumerate(rule.TRIPLES):
                    proper = rule.corners(triple)[:7]
                    if set(proper) != {m for m in allowed if (m & triple) == m}:
                        raise ValueError("Wrong subset inputs")
                    np.testing.assert_array_equal(sites[i], saved[seed,round(100*strength),case,triple])
                    indices = [rule.LOW.index(m) for m in proper]
                    middle = torch.cat((low[indices],predicted.middle[i:i+1]))
                    block = net.block3
                    states = PairStates(middle,block.bn1(block.conv1(middle)),block.shortcut(middle),
                                        empty.first[0],empty.second[0])
                    state = LockedBlock(net,states,list(range(8)),sites[i],classes)
                    yield dict(seed=seed,strength=strength,case=case,mask=triple),state


def observation_states(inputs, seed):
    for key,state,_,_ in inputs.samples(seed,"test"):
        yield key,state


def check_history(inputs, archive, selection):
    """核对六模型基线及 291 的 H、HK、16 通道八态参考和解除开关后的得分。"""
    folder = inputs.previous.parent
    targets = folder/"dsprites_outside_channels_20261126"
    anchor = folder/"dsprites_pair_origins_20261126"
    remaining = folder/"dsprites_remaining_routes_20261126"
    verify(targets, {"candidate_cases.csv":"875458cfa5ae63854ee9797297a0f7d0c54ee3616be4101e82d8a0139cd9ca88"})
    verify(anchor, {"case_effects.csv":"072b1d9e8deaaff36805fed17a32ae0055ff8d889b0f94e42273d97eb3251df3"})
    verify(anchor, {"coverage_cases.csv":js(anchor/"coverage_checks.json")["files"]["coverage_cases.csv"]})
    verify(remaining, {"cases.csv":"37041a07f04fcf5919d249fb1ac30b0f7741bc1578d00e84cd047a73849ea618"})
    rows = {tuple(key):v for key,v in zip(archive["keys"],archive["values"])}
    errors, counts = {}, {}
    def compare(name, actual, expected):
        error = float(np.max(abs(np.asarray(actual)-np.asarray(expected))))
        if not np.isfinite(error) or error > 1e-8:
            raise ArithmeticError((name,error))
        errors[name] = max(errors.get(name,0.), error)
        counts[name] = counts.get(name,0)+1
    def key(r,seed,role):
        return seed,round(100*float(r["strength"])),int(r["case"]),int(r["mask"]),role
    for r in read_csv(targets/"candidate_cases.csv"):
        data = rows[key(r,int(r["seed"]),ROLES.index(r["candidate"]))][ARMS.index("base")]
        compare("six_model_original",data[:4],[float(r[k]) for k in ("y","endpoint","output_first","output_second")])
    tags = [label(selection[str(ANCHOR)][role]["pair"]) for role in ROLES]
    names = {"base":"base","h_pair":"h","rescue_k_pair":"hk"}
    for r in read_csv(anchor/"case_effects.csv"):
        if r["arm"] in names:
            data = rows[key(r,ANCHOR,tags.index(r["pair"]))][ARMS.index(names[r["arm"]])]
            compare("291_original_H_HK", data, [float(r[k]) for k in FIELDS])
    for r in read_csv(anchor/"coverage_cases.csv"):
        if r["budget"] == "top16":
            for mode in ("fixed","free"):
                data = rows[key(r,ANCHOR,tags.index(r["pair"]))][ARMS.index(mode+"16")]
                compare("291_eight_state_16", data[:4], [float(r[mode+"_"+k]) for k in ("y","endpoint","a","b")])
    for r in read_csv(remaining/"cases.csv"):
        if int(r["seed"]) == ANCHOR:
            compare("291_unlocked", rows[key(r,ANCHOR,0)][ARMS.index("natural_base"),0], float(r["natural"]))
    expected = {"six_model_original":1728,"291_original_H_HK":864,"291_eight_state_16":576,"291_unlocked":144}
    if counts != expected:
        raise ValueError(counts)
    return dict(counts=counts, max_abs=errors)


def main(phase, assets, out, device):
    verify(out, js(out/"selection_seal.json")["files"])
    inputs = Inputs(assets,device)
    spec = js(out/"protocol.json")
    if spec["design"] != sha(HERE/"DESIGN.md") or spec["development_code"] != sha(HERE/"develop.py"):
        raise ValueError("Development protocol differs")
    for name in ("split","seeds","weights_and_panel","fits"):
        if spec["inputs"][name] != inputs.spec[name]:
            raise ValueError("Input differs: "+name)
    selection = js(out/"selection.json")
    predict = phase == "predict"
    output = "predictions" if predict else "measurements"
    seal = out/("prediction_seal.json" if predict else "measurement_seal.json")
    if seal.exists():
        raise FileExistsError(seal)
    frozen_positions = {}
    if not predict:
        receipt = js(out/"prediction_seal.json")
        verify(out, {**receipt["files"],"selection_seal.json":receipt["selection"]})
        verify(HERE, receipt["code"])
        with np.load(out/"predictions.npz",allow_pickle=False) as archive:
            frozen_positions = dict(zip(map(tuple,archive["keys"]),archive["positions"]))

    keys, metadata, values, positions, patterns = [],[],[],[],[]
    for seed in inputs.seeds:
        samples = forecasts(inputs,seed) if predict else observation_states(inputs,seed)
        for info,state in samples:
            md = meta(inputs,info)
            unlocked = without_locks(state) if seed == ANCHOR else None
            for i,role in enumerate(ROLES):
                key = (seed,round(100*info["strength"]),info["case"],info["mask"],i)
                pos = None if predict else frozen_positions[key]
                data, coords, bits = measures(state,selection[str(seed)][role],key,pos,unlocked)
                keys.append(key)
                metadata.append([md["recipient"],md["donor"],md["size"],md["angle"]])
                values.append(data)
                positions.append(coords)
                patterns.append(bits)
        print(phase,seed,flush=True)
    if len(keys) != 1728 or len(set(keys)) != len(keys):
        raise ValueError("Incomplete six-model record set")
    arrays = dict(keys=np.asarray(keys,dtype=np.int32), metadata=np.asarray(metadata,dtype=np.int16),
                  values=np.stack(values), positions=np.stack(positions), gate_bits=np.stack(patterns),
                  arms=np.array(ARMS), fields=np.array(FIELDS))
    np.savez_compressed(out/(output+".npz"),**arrays)
    if predict:
        put(seal,dict(utc=stamp(), device=device, selection=sha(out/"selection_seal.json"), code=checksums(HERE,CODE),
                      records=len(keys), observed_source_masks=list(inputs.rule.LOW),
                      files=checksums(out,("predictions.npz",))))
    else:
        previous = check_history(inputs,arrays,selection)
        put(out/"history_checks.json",previous)
        put(seal,dict(utc=stamp(), device=device, predictions=sha(out/"prediction_seal.json"),
                      records=len(keys), files=checksums(out,("measurements.npz","history_checks.json"))))
    print("Sealed",phase,len(keys),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("predict","measure"))
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args = p.parse_args()
    main(args.phase,args.assets.resolve(),args.out.resolve(),args.device)
