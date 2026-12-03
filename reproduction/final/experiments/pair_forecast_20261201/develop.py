"""在每个模型自己的开发图像上筛选 H、K、16 个中继通道及形状基线。"""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pair_origins_20261126"))
from coverage import upstream_terms
from mechanism import (Inputs, balance, candidate_readouts, checksums, js, label, meta, middle_block,
                       put, restored, selected_tail, sha, signs, source, stamp, verify, write_csv)
from paths import model_third, third

ROLES = ("reinforce_pair", "cancel_pair")
ANCHOR = 202609291


def channel_order(states, pair):
    """每步选择使两条固定开关读数的开发重建误差最小的剩余通道。"""
    parts = np.stack([upstream_terms(s, pair)[0] for _, s in states])
    residual = parts.sum(axis=1)
    chosen = []
    while len(chosen) < 32:
        pool = sorted(set(range(32)).difference(chosen))
        losses = ((residual[:, None] - parts[:, pool]) ** 2).mean(axis=(0, 2))
        winner = min(zip(losses.round(12), pool))[1]
        chosen.append(winner)
        residual -= parts[:, winner]
    return chosen


def screen(states, spec, stage, count, log, seed):
    pools = {}
    for role, item in spec.items():
        channels = range(32) if count == 1 else sorted(item[stage + "_pool"])
        pools[role] = list(combinations(channels, count))
    candidates = sorted(set().union(*pools.values()))
    positions = {channels: i for i, channels in enumerate(candidates)}
    scores = {role: [] for role in ROLES}
    targets = [j for role in ROLES for j in spec[role]["pair"]]
    for _, state in states:
        if stage == "H":
            both = candidate_readouts(state, candidates, targets)
        for i, role in enumerate(ROLES):
            pair = spec[role]["pair"]
            base = state.phi[pair].cpu().numpy()
            if stage == "H":
                rows = [positions[c] for c in pools[role]]
                new = both[rows, 2*i:2*i+2]
                first, second = balance(base), balance(new)
                flipped = signs(first) * signs(second) == -1
                scores[role].append(np.column_stack((np.where(flipped, np.minimum(abs(first), abs(second)), 0),
                                                      abs(first-second))))
            else:
                altered = middle_block(state, spec[role]["H"])
                _, _, post = selected_tail(state, altered.act, altered.skip, pair)
                before = (third(post).mean((-2, -1))*state.weights[pair]).cpu().numpy()
                after = candidate_readouts(state, pools[role], pair, altered=altered)
                gain = np.sum((before-base)**2) - np.sum((after-base)**2, axis=1)
                scores[role].append(np.column_stack((gain, np.zeros_like(gain))))
    for role in ROLES:
        gain = np.mean(scores[role], axis=0)
        ordered = sorted(range(len(gain)), key=lambda i: (-round(gain[i,0],10), -round(gain[i,1],10), pools[role][i]))
        for rank, j in enumerate(ordered, 1):
            group = pools[role][j]
            log.append(dict(seed=seed, role=role, stage=stage, count=count, rank=rank,
                            channels="+".join(map(str,group)), primary=gain[j,0], secondary=gain[j,1]))
        if count == 1:
            spec[role][stage+"_pool"] = [pools[role][j][0] for j in ordered[:8]]
        else:
            spec[role][stage] = list(pools[role][ordered[0]])


def baselines(inputs, states, spec, seed):
    rows = []
    for key, state in states:
        md = meta(inputs, key)
        for role, choice in spec.items():
            pair = choice["pair"]
            altered = middle_block(state, choice["H"])
            relay = restored(altered.act, state.first, choice["K"])
            ys = [float(model_third(state.model, state.last_activation(state.second_conv(a) + altered.skip),
                                    state.classes)) for a in (altered.act, relay)]
            a, b = state.phi[pair].cpu().numpy()
            rows.append(dict(seed=seed, **md, role=role, a=a, b=b,
                             relation=int(signs(balance(np.array([a,b])))), y=float(state.y),
                             dh=ys[0]-float(state.y), dk=ys[1]-ys[0]))
    return rows


def main(assets, out, device):
    inputs = Inputs(assets, device)
    previous = source(inputs)
    targets = js(previous/"selection.json")
    anchor = previous.parent/"dsprites_pair_origins_20261126"
    verify(anchor, {"selection.json":"1e3311bfb220610451336f07135b011c1c876c5a7d941d83fe96156581cdb1ed",
                    "coverage_order.json":"3d35982fd0bcdc2e03cdb27988683f37d44f0ff6175a600e6916fc73b1337e89"})
    out.mkdir(parents=True, exist_ok=True)
    if (out/"selection_seal.json").exists():
        raise FileExistsError(out/"selection_seal.json")
    protocol = dict(device=device, inputs=inputs.spec, design=sha(HERE/"DESIGN.md"),
                    development_code=sha(Path(__file__)), targets=sha(previous/"selection.json"))
    protocol_file = out/"protocol.json"
    if protocol_file.exists():
        saved = js(protocol_file)
        if {k:v for k,v in saved.items() if k != "utc"} != protocol:
            raise ValueError("Cannot resume with a different development protocol")
    else:
        put(protocol_file, dict(utc=stamp(), **protocol))
    digest = sha(protocol_file)
    parts = out/"development_parts"
    parts.mkdir(exist_ok=True)
    selection, log, rows = {}, [], []
    for seed in inputs.seeds:
        checkpoint = parts/f"{seed}.json"
        if checkpoint.exists():
            record = js(checkpoint)
            if record["protocol"] != digest or len(record["rankings"]) != 240 or len(record["cases"]) != 144:
                raise ValueError(f"Invalid development checkpoint for {seed}")
            selection[str(seed)] = record["selection"]
            log.extend(record["rankings"])
            rows.extend(record["cases"])
            continue
        model_log = []
        states = [(k,s) for k,s,_,_ in inputs.samples(seed,"development")]
        if len(states) != 72:
            raise ValueError("Expected 18 development pairs and four masks")
        spec = {role:dict(pair=targets[str(seed)][role]) for role in ROLES}
        for stage in ("H", "K"):
            for count in (1, 2):
                screen(states, spec, stage, count, model_log, seed)
        for i, (role, item) in enumerate(spec.items()):
            item["order"] = channel_order(states, item["pair"])
            rng = np.random.default_rng([20261126, seed % 1000, 7+i])
            draw = rng.choice(sorted(set(range(32))-set(item["K"])), 4, replace=False).tolist()
            item["K_random"] = [sorted(draw[:2]), sorted(draw[2:])]
            if seed == ANCHOR:
                tag = label(item["pair"])
                old = js(anchor/"selection.json")[tag]
                if any(item[k] != old[k] for k in ("H","K","K_random")) or item["order"] != js(anchor/"coverage_order.json")["orders"][tag]:
                    raise ValueError("Model 291 selection does not reproduce")
        model_rows = baselines(inputs, states, spec, seed)
        put(checkpoint, dict(protocol=digest, selection=spec, rankings=model_log, cases=model_rows))
        log.extend(model_log)
        rows.extend(model_rows)
        selection[str(seed)] = spec
        print("Selected development routes", seed, flush=True)
        del states
    put(out/"selection.json", selection)
    write_csv(out/"development_rankings.csv", log)
    write_csv(out/"development_cases.csv", rows)
    put(out/"selection_seal.json", dict(utc=stamp(), files=checksums(out, ("protocol.json","selection.json",
        "development_rankings.csv","development_cases.csv"))))
    for seed in inputs.seeds:
        (parts/f"{seed}.json").unlink()
    parts.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = parser.parse_args()
    main(args.assets.resolve(), args.out.resolve(), args.device)
