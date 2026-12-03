"""在模型 291 的开发配对检查七个低阶输入、通道预测和整网读出。"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "pair_origins_20261126"))
from mechanism import PAIRS, SEED, label, middle_block, restored
from paths import LockedBlock, PairStates, channel_terms, model_third
from run import FIT, PROTOCOL, js, location, verify


def development_check(assets, device):
    frozen, reference, source = location(assets)
    sys.path.insert(0, str(source))
    import dsprites_teacher as teacher
    import gates

    rule = gates.rule
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    teacher.configure()
    verify(reference, {"protocol.json": PROTOCOL, "fit_freeze.json": FIT})
    protocol = js(reference / "protocol.json")
    fit_name = f"fit/{SEED}.json"
    verify(reference, {fit_name: js(reference / "fit_freeze.json")["files"][fit_name]})
    fit = js(reference / fit_name)
    data = "dsprites_shape_donor_20261010/panel/data.npz"
    weight = f"dsprites_20260929/seed_{SEED}/teacher.pt"
    verify(frozen, {p: protocol["inputs"]["runs/" + p] for p in (data, weight)})
    experiment_root = assets / "reproduction/final" if (assets / "reproduction/held_condition").is_dir() else assets
    previous = experiment_root / "runs/dsprites_pair_origins_20261126"
    verify(previous, {"selection.json": "1e3311bfb220610451336f07135b011c1c876c5a7d941d83fe96156581cdb1ed",
                      "coverage_order.json": "3d35982fd0bcdc2e03cdb27988683f37d44f0ff6175a600e6916fc73b1337e89"})
    selected = js(previous / "selection.json")
    orders = js(previous / "coverage_order.json")["orders"]
    with np.load(frozen / data, allow_pickle=False) as archive:
        panel = {name: archive[name] for name in ("images", "pairs", "labels", "factors")}
    split = rule.split_panel(panel)
    cases = split["development"]
    if cases != protocol["split"]["development"]["cases"] or len(cases) != 18:
        raise ValueError("Development split changed")
    net = teacher.DSpritesCNN()
    net.load_state_dict(torch.load(frozen / weight, weights_only=True, map_location="cpu"))
    net = net.double().to(device).eval().requires_grad_(False)
    bank = rule.source_bank(net, panel, cases, device)

    # 观测输入只经此函数生成。四个三组共用 11 个低阶子集，每个目标取其中七个。
    generate = rule.mixed_sources
    observed = set()
    def low_only(recipient, donor, masks, strength):
        masks = tuple(masks)
        if any(mask not in rule.LOW for mask in masks):
            raise ValueError(f"Unexpected source mask {masks}")
        observed.update(masks)
        return generate(recipient, donor, masks, strength)

    counts = Counter()
    max_error = 0.0
    def check_readout(state, final_map, condition):
        nonlocal max_error
        parts = channel_terms(final_map, state.weights)
        score = model_third(net, final_map, state.classes)
        error = abs(float(parts.sum() - score))
        if not np.isfinite(error) or error > 1e-9:
            raise ArithmeticError((condition, error))
        max_error = max(error, max_error)
        counts[condition] += 1

    with torch.no_grad(), patch.object(rule, "mixed_sources", low_only):
        for case in cases:
            recipient, donor = map(int, panel["pairs"][case])
            classes = tuple(map(int, panel["labels"][[recipient, donor]]))
            inputs = bank[recipient], bank[donor]
            _, predicted, empty, _, _ = gates.forecast(net, *inputs, classes, 1.0, fit)
            sites = gates.point_lists(net, predicted, empty, classes, SEED, 1.0, case)[:, 0]
            low_middle = net.block2(rule.mixed_sources(*inputs, rule.LOW, 1.0))
            for i, triple in enumerate(rule.TRIPLES):
                seven = rule.corners(triple)[:7]
                if set(seven) != {m for m in rule.LOW if m & triple == m}:
                    raise ValueError("Wrong proper subsets")
                rows = [rule.LOW.index(mask) for mask in seven]
                # 第八项由七个子集预测，捷径也由这个预测中间场计算。
                middle = torch.cat((low_middle[rows], predicted.middle[i:i+1]))
                block = net.block3
                stages = PairStates(middle, block.bn1(block.conv1(middle)), block.shortcut(middle),
                                    empty.first[0], empty.second[0])
                state = LockedBlock(net, stages, list(range(8)), sites[i], classes)
                for pair in PAIRS:
                    tag = label(pair)
                    channels = orders[tag][:16]
                    sparse = restored(state.first[:1].expand_as(state.first), state.first, channels)
                    terminal_z = state.second_conv(sparse) + state.skip
                    free = state.last_activation(terminal_z)
                    check_readout(state, free, "top16_free")
                    fixed = free.clone()
                    fixed[:, list(pair)] = terminal_z[:, list(pair)] * state.g0_last[list(pair)]
                    check_readout(state, fixed, "top16_fixed")
                    # 干预预测的八个角与主预测共用同一组七个实测输入。
                    altered = middle_block(state, selected[tag]["H"])
                    relay = restored(altered.act, state.first, selected[tag]["K"])
                    for name, active in (("H_block", altered.act), ("H_block_K_restore", relay)):
                        final = state.last_activation(state.second_conv(active) + altered.skip)
                        check_readout(state, final, name)

    expected = len(cases) * len(rule.TRIPLES) * len(PAIRS)
    if set(observed) != set(rule.LOW) or len(counts) != 4 or set(counts.values()) != {expected}:
        raise ValueError("Incomplete development check")
    return dict(status="PASS", device=device, seed=SEED, images=len(bank), development_pairs=len(cases),
                targets=len(cases)*len(rule.TRIPLES), pair_forecasts=expected,
                observed_source_masks=sorted(observed), conditions=dict(counts),
                maximum_additivity_error_logit=max_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=LAB)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(development_check(args.assets.resolve(), args.device), ensure_ascii=False, indent=2))
