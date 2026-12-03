"""在给定的八个中间场上传递通道和开关干预。第八个场可来自预测或实测。"""
import numpy as np
import torch

from develop import middle_block, restored
from paths import LockedBlock, PairStates, channel_terms, third

FIELDS = ("y", "endpoint", "a", "b", "other30")
ARMS = ("base", "fixed16", "free16", "h", "hk", "random_k1", "random_k2",
        "site1", "site2", "site12", "random_sites1", "random_sites2",
        "natural_base", "natural_h", "natural_hk")
SITE_ARMS = ("target", "random1", "random2")


def readout(s, active, pair):
    """从分类头量得两种得分，从末层激活独立分解两条目标与其余通道。"""
    logits = s.model.readout(active.mean((-2,-1)))
    r, d = s.classes
    margin = logits[:, d] - logits[:, r]
    parts = channel_terms(active, s.weights)
    rest = [j for j in range(len(parts)) if j not in pair]
    row = np.asarray([third(margin).item(), margin[-1].item(), parts[pair[0]].item(),
                      parts[pair[1]].item(), parts[rest].sum().item()])
    if not np.all(np.isfinite(row)) or abs(row[0]-sum(row[2:])) > 1e-9:
        raise ArithmeticError("Channel sum and real readout disagree")
    return row


def without_locks(s):
    stages = PairStates(s.middle, s.z1, s.skip, s.g0_first, s.g0_last)
    return LockedBlock(s.model, stages, list(range(8)), np.full((2,64),-1), s.classes)


def shortlist(s, changed_z, changed_gates, pair, key):
    """按七态预计的三阶得分变化选坐标，随机表按同通道、同代表角点变化方向匹配。"""
    delta_gate = s.last_gates[:,pair].int() - changed_gates[:,pair].int()
    channels, height, width = delta_gate.shape[1:]
    pieces = changed_z[:,pair] * delta_gate * s.weights[pair,None,None] / (height*width)
    impact = np.round(abs(third(pieces).flatten().cpu().numpy()), 12)
    corner = np.abs(pieces.flatten(1).cpu().numpy()).round(12).argmax(0)
    shifts = delta_gate.flatten(1).cpu().numpy()
    # 预激活恰为零时仍可有开闭差。并列角按原八态顺序，优先取有开闭差的角。
    ids = np.arange(len(impact))
    bad = (shifts[corner,ids] == 0) & (shifts != 0).any(0)
    corner[bad] = np.argmax(shifts[:,bad] != 0, axis=0)
    direction = shifts[corner,ids]
    pool = np.flatnonzero((shifts != 0).any(0))
    selected = pool[np.lexsort((pool,-impact[pool]))[:2]]
    lists = [selected.tolist()]
    for replica in (1,2):
        rng = np.random.default_rng([*key, replica])
        picks = []
        for point in selected:
            matched = pool[(pool // (height*width) == point // (height*width)) & (direction[pool] == direction[point])]
            available = np.setdiff1d(matched, np.r_[selected, np.asarray(picks, dtype=int)])
            if not len(available):
                available = np.setdiff1d(matched,picks)
            picks.append(int(rng.choice(available)))
        lists.append(picks)
    coords = np.full((3,2,3), -1, dtype=np.int16)
    for group, flat in enumerate(lists):
        for j, pt in enumerate(flat):
            c,y,x = np.unravel_index(pt,(channels,height,width))
            coords[group,j] = (pair[c],y,x)
    return coords


def measures(s, item, key, positions=None, unlocked=None):
    pair = item["pair"]
    out = {}
    def observe(name, field):
        out[name] = readout(s, field, pair)
    observe("base", s.last)
    sparse = restored(s.first[:1].expand_as(s.first), s.first, item["order"][:16])
    z = s.second_conv(sparse) + s.skip
    free = s.last_activation(z)
    observe("free16", free)
    fixed = free.clone()
    fixed[:,pair] = z[:,pair]*s.g0_last[pair]
    observe("fixed16", fixed)

    altered = middle_block(s, item["H"])
    h_z = s.second_conv(altered.act) + altered.skip
    h_gates = torch.where(s.last_sites, s.g0_last, h_z>0)
    h_final = h_z * h_gates
    observe("h", h_final)
    for name, channels in zip(("hk","random_k1","random_k2"), [item["K"],*item["K_random"]]):
        relay = restored(altered.act, s.first, channels)
        observe(name, s.last_activation(s.second_conv(relay) + altered.skip))

    if positions is None:
        positions = shortlist(s,h_z,h_gates,pair,key)
    bits = np.full((3,2,2), -1, dtype=np.int16)
    for group, subset in enumerate(positions):
        for idx, (c,y,x) in enumerate(subset):
            if c >= 0:
                for g, field in enumerate((s.last_gates, h_gates)):
                    bits[group,idx,g] = np.packbits(field[:,c,y,x].cpu().numpy(),bitorder="little")[0]
    for name, coords in (("site1",positions[0,:1]),("site2",positions[0,1:]),
                         ("site12",positions[0]),("random_sites1",positions[1]),("random_sites2",positions[2])):
        patched = h_final.clone()
        for c,y,x in coords:
            if c >= 0:
                patched[:,c,y,x] = h_z[:,c,y,x] * s.last_gates[:,c,y,x]
        observe(name, patched)
    error = max(abs(out["site12"] - out["site1"] - out["site2"] + out["h"]))
    if error > 1e-9:
        raise ArithmeticError("Terminal joint and both single replays differ")

    if unlocked is not None:
        u = unlocked
        h = middle_block(u,item["H"])
        relay = restored(h.act,u.first,item["K"])
        for name, active in (("natural_base",u.last), ("natural_h",(u.second_conv(h.act)+h.skip).relu()),
                             ("natural_hk",(u.second_conv(relay)+h.skip).relu())):
            out[name] = readout(u,active,pair)
    data = np.stack([out.get(name, np.full(len(FIELDS),np.nan)) for name in ARMS])
    return data, positions, bits
