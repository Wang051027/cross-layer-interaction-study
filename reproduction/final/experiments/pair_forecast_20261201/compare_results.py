"""独立核对开发名单、逐例浮点读出、预测坐标、开关位图和各项判据。"""
import argparse
from pathlib import Path

import numpy as np

from develop import HERE, js, put, sha, verify
from verify_replay import compare_table

TABLES = ("development_rankings","development_cases","directions","output_errors","interventions",
          "restorations","gates","unlocked","factor_cells","model_scores","replication","case_scores","gate_coordinates")


def receipt(folder):
    selected = js(folder/"selection_seal.json")
    predicted = js(folder/"prediction_seal.json")
    measured = js(folder/"measurement_seal.json")
    scores = js(folder/"score_checks.json")
    verify(folder,selected["files"])
    verify(folder,{"selection_seal.json":predicted["selection"], **predicted["files"]})
    verify(folder,{"prediction_seal.json":measured["predictions"], **measured["files"]})
    verify(folder,{"measurement_seal.json":scores["measurement"], **scores["files"]})
    verify(HERE, {**predicted["code"], **scores["code"]})
    if scores["status"] != "PASS" or not scores["lower_seven_gate_bits_equal"]:
        raise ValueError("Seven-state reference differs")
    return dict(device=measured["device"], selection=sha(folder/"selection.json"),
                prediction_seal=measured["predictions"], measurement_seal=scores["measurement"])


def main(reference,replay,out):
    if reference.resolve()==replay.resolve():
        raise ValueError("Comparison requires independent runs")
    records = [receipt(p) for p in (reference,replay)]
    if js(reference/"selection.json") != js(replay/"selection.json"):
        raise ValueError("Frozen channel rankings or random controls differ")
    raw = {}
    for filename in ("predictions","measurements"):
        with np.load(reference/(filename+".npz"),allow_pickle=False) as a, np.load(replay/(filename+".npz"),allow_pickle=False) as b:
            for key in ("keys","metadata","arms","fields","positions","gate_bits"):
                np.testing.assert_array_equal(a[key],b[key])
            np.testing.assert_allclose(a["values"],b["values"],rtol=0,atol=1e-8,equal_nan=True)
            raw[filename]=float(np.nanmax(abs(a["values"]-b["values"])))
    tables = {name:compare_table(name,reference,replay) for name in TABLES}
    maximum = max(*raw.values(), *(table["max_abs"] for table in tables.values()))
    put(out,dict(status="PASS",devices=records,selection_identical=True,positions_and_bits_identical=True,
                 raw_max_abs=raw,tables=tables,maximum=maximum,tolerance=1e-8))
    print(f"Matched both raw archives, all site coordinates and {len(TABLES)} tables. Max {maximum:.3g}.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("replay",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    main(a.reference,a.replay,a.out)
