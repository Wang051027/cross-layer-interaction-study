"""按模型展示预定的通道方向、上游阻断和中继恢复三个检验。"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


def main(run):
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if n in available), None)
    if font:
        plt.rcParams["font.family"] = font
    def label(chinese,english):
        return chinese if font else english
    with (run/"model_scores.csv").open(encoding="utf-8",newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["group"]=="all" and float(r["strength"])==1.]
    fig, axes = plt.subplots(1,3,figsize=(12.1,4.05),layout="constrained")
    for ax,metric,title in zip(axes,("direction","dh","dk"),
            (label("末层通道方向","Pair direction"),label("阻断上游 H","Upstream block"),
             label("恢复中继 K","Relay restoration"))):
        subset = sorted((r for r in rows if r["test"]==metric),key=lambda r:int(r["seed"]))
        x = np.arange(len(subset))
        names = (label("七态重算","Seven-state"), label("固定开关","Fixed gates") if metric=="direction" else label("零变化","Zero change"),
                 label("开发多数类","Dev majority") if metric=="direction" else label("开发均值","Dev mean"))
        for field,offset,color,marker,legend in zip(("method","control1","control2"),(-.17,0,.17),
                ("#146558","#555e73","#aa5c23"),("o","s","^"),names):
            y = [float(r[field]) if r[field] else np.nan for r in subset]
            ax.scatter(x+offset,y,color=color,marker=marker,s=40,label=legend,zorder=3)
        ax.set_xticks(x,[r["seed"][-3:] for r in subset])
        ax.axvline(.5,color="#aaa",linestyle=":",linewidth=.8)
        ax.set_title(title,loc="left")
        ax.set_xlabel(label("模型","Model"))
        ax.set_ylabel(label("均衡准确率","Balanced accuracy") if metric=="direction"
                      else label("三阶得分变化的相对误差","Normalized RMS error"))
        if metric=="direction":
            ax.set_ylim(0,1.03)
            ax.axhline(.5,color="#aaa",ls=":",lw=.8)
        else:
            ax.set_ylim(bottom=0)
            ax.axhline(1,color="#aaa",ls=":",lw=.8)
        ax.grid(axis="y",color="#e4e6e8",lw=.6)
        ax.spines[["right","top"]].set_visible(False)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.19),ncol=3,frameon=False,fontsize=8,
                  handletextpad=.15,columnspacing=.6)
    fig.savefig(run/"pair_forecast.png",dpi=165,bbox_inches="tight",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    main(parser.parse_args().run)
