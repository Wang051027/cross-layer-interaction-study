"""从冻结图像及模型重建六模型的开发筛选、七态预测、真实干预和评分。"""
import argparse
from datetime import datetime
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parents[1]
RUN = "dsprites_pair_forecast_20261204"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = next((p for p in HERE.parents if (p/"reproduction/held_condition").is_dir()), BUNDLE)
    assets = args.assets.resolve() if args.assets else root
    name = "pair-forecast-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = args.out.resolve() if args.out else root/"local_output"/name
    reference = BUNDLE/"runs"/RUN
    if out==reference or reference in out.parents:
        raise ValueError("Choose a separate directory for replay")
    def execute(script,*argv):
        subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/script),*map(str,argv)],check=True)
    opts = ("--assets",assets,"--out",out,"--device",args.device)
    if not (out/"selection_seal.json").exists():
        execute("develop.py",*opts)
    if not (out/"prediction_seal.json").exists():
        execute("held.py","predict",*opts)
    if not (out/"measurement_seal.json").exists():
        execute("held.py","measure",*opts)
    execute("score_held.py",out)
    execute("compare_results.py",reference,out,"--out",out/"replay_comparison.json")
    execute("figure_results.py",out)
    print(out)


if __name__=="__main__":
    main()
