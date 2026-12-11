"""Plot the executed-target counterfactual from replay_act_prior_commands.py outputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

STAGES = {
    "approach": ("接近", "#2766a1"),
    "push": ("推进", "#ca5128"),
    "retract": ("撤回", "#188168"),
    "rest": ("观察／回位", "#747d89"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    with (args.replay/"steps.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = json.loads((args.replay/"summary.json").read_text())
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "Droid Sans Fallback", "Microsoft YaHei", "SimHei"):
        if name in fonts:
            plt.rcParams["font.family"] = [name, "DejaVu Sans"]
            break
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,
                         "font.size":11, "figure.facecolor":"white"})
    fig = plt.figure(figsize=(13,7))
    grid = fig.add_gridspec(5,2,width_ratios=(2.3,1),left=.08,right=.97,bottom=.18,top=.81,hspace=.35,wspace=.26)
    fig.text(.08,.95,"ACT 姿态先验改变了多少关节命令？",fontsize=21,weight="bold")
    fig.text(.08,.895,"固定五条发布轨迹，比较系数 0.15 与 0。每个点取同一步十二个臂关节中的最大绝对差。",fontsize=12)
    scale=1000.
    top=scale*result["peak"]["abs_max_rad"]*1.13
    for j,lid in enumerate((0,3,5,6,9)):
        ax=fig.add_subplot(grid[j,0])
        series=[r for r in rows if int(r["layout"])==lid]
        for stage, (_,color) in STAGES.items():
            subset=[r for r in series if r["stage"]==stage]
            ax.scatter([int(r["step"]) for r in subset],[scale*float(r["abs_max_rad"]) for r in subset],
                       s=3,color=color,alpha=.82,linewidths=0)
        ax.set_ylim(-.04*top,top)
        ax.set_xlim(0,1510)
        ax.set_ylabel(f"布局 {lid}",rotation=0,labelpad=24,va="center")
        ax.grid(axis="y",alpha=.19)
        if j==0:
            ax.set_title("逐步差值（mrad）",loc="left",pad=8)
        if j!=4:
            ax.tick_params(axis="x",labelbottom=False)
        else:
            ax.set_xlabel("历史轨迹动作号")
        if lid==result["peak"]["layout"]:
            ax.scatter([result["peak"]["step"]],[scale*result["peak"]["abs_max_rad"]],
                       s=44,facecolors="none",edgecolors="black",zorder=5)
    ax=fig.add_subplot(grid[:,1])
    ax.set_title("各阶段命令差的分布（mrad）",loc="left",pad=8)
    for j,(stage,(label,color)) in enumerate(STAGES.items()):
        group=result["stages"][stage]
        vals=scale*np.array([group[k] for k in ("median","p95","peak")])
        ax.hlines(j,0,vals[-1],color=color,alpha=.45)
        for pos,marker in zip(vals,("o","s","D")):
            ax.scatter(pos,j,marker=marker,color=color,s=46)
        ax.text(0,j+.22,f'{group["steps"]:,} 步',color="#515968",fontsize=10)
    ax.set_yticks(range(4),[s[0] for s in STAGES.values()])
    ax.set_ylim(3.62,-.45)
    ax.set_xlim(-.035*top,top)
    ax.set_xlabel("十二关节最大绝对差（mrad）")
    ax.grid(axis="x",alpha=.19)
    ax.legend(handles=[Line2D([],[],marker=m,color="#374151",linestyle="none",label=s)
                       for m,s in (("o","中位数"),("s","P95"),("D","最大值"))],
              loc="upper left",bbox_to_anchor=(0,-.15),ncol=3,frameon=False,columnspacing=.7,handletextpad=.2)
    fig.legend(handles=[Line2D([],[],marker="o",color=c,linestyle="none",label=l)
                        for l,c in STAGES.values()],loc="lower left",bbox_to_anchor=(.07,.055),
               frameon=False,ncol=4,columnspacing=1.1)
    fig.text(.08,.026,"已用开启组核对原生关节末目标；关闭组为同观测反事实。阶段按控制器发出的目标标注，未测接触力。",fontsize=10,color="#45505e")
    fig.savefig(args.figure,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    main()
