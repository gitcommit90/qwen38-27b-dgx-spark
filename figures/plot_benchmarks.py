#!/usr/bin/env python3
"""Regenerate the publication-quality benchmark summary from repository measurements."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "benchmark-summary"
PALETTE = {
    "blue": "#0F4D92", "blue2": "#3775BA", "green": "#8BCF8B",
    "green2": "#AADCA9", "red": "#B64342", "pink": "#E9A6A1",
    "gray": "#767676", "light": "#CFCECE", "dark": "#272727",
}
plt.rcParams.update({
    "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 12, "axes.titlesize": 15, "axes.labelsize": 12,
    "axes.linewidth": 1.8, "axes.spines.right": False,
    "axes.spines.top": False, "legend.frameon": False,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})

def label_bars(ax, bars, fmt="{:.1f}"):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(fmt.format(h), (bar.get_x()+bar.get_width()/2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    va="bottom", fontsize=10, fontweight="bold")

def finish(fig):
    fig.tight_layout(pad=1.5)
    fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")

data=json.loads((ROOT/"bench_results_dflash2.json").read_text())["standard_target_k7"]
series=[("DSpark",data["dspark"],PALETTE["light"]),("DFlash 2",data["dflash2"],PALETTE["blue"])]
fig,axes=plt.subplots(1,3,figsize=(14.5,4.5)); fig.suptitle("Qwen3.8 27B NVFP4 — K=7 drafter comparison on one DGX Spark",fontsize=18,fontweight="bold")
metrics=[("fresh_code_tok_s","Fresh-code decode","tokens/s","{:.2f}"),("fresh_acceptance_pct","Draft acceptance","percent","{:.1f}%"),("fresh_tokens_per_target_pass","Tokens / target pass","tokens","{:.2f}")]
for ax,(key,title,ylabel,fmt) in zip(axes,metrics):
 bars=ax.bar([s[0] for s in series],[s[1][key] for s in series],color=[s[2] for s in series],edgecolor="black",linewidth=1.2); label_bars(ax,bars,fmt)
 ax.set(title=title,ylabel=ylabel); ax.grid(axis="y",alpha=.18)
fig.text(.5,.005,"Source: bench_results_dflash2.json · standard NVIDIA target · fresh code generation · prefix cache disabled",ha="center",color=PALETTE["gray"],fontsize=9)
finish(fig)
