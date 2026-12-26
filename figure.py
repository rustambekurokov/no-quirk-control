"""Draws figure1.png from results.csv."""
import matplotlib.pyplot as plt
import pandas as pd

INK, GREY, FAULTY, CLEAN = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": INK})
d = pd.read_csv("results.csv", names=["task", "version", "detector", "n", "name_effect", "auc", "lo", "hi", "new", "new_lo", "new_hi"]).drop_duplicates(["task", "version", "detector"], keep="last")
NAMES = {"addition_increment0": "Addition", "subtraction_increment0": "Subtraction", "multiplication_increment0": "Multiplication", "modularaddition_increment0": "Modular addition",
         "squaring_increment0": "Squaring", "population": "Population", "hemisphere": "Hemisphere", "capitals": "Capitals", "authors": "Authors", "nli": "Entailment", "sciq": "Science questions", "sentiment": "Sentiment"}
tasks = [t for t in NAMES if t in set(d.task)]


def style(ax, rows):
    ax.set(xlim=(.18, 1.04), ylim=(len(rows) - .4, -.6), xticks=[.25, .5, .75, 1], xticklabels=["0.25", "0.5\nguessing", "0.75", "1.0\nperfect"], yticks=range(len(rows)), yticklabels=rows)
    ax.axvline(.5, color="#bbbbbb", lw=1, zorder=0)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", lw=1)
    ax.set_axisbelow(True)


fig, axes = plt.subplots(1, 3, figsize=(10, .36 * len(tasks) + 2.1), sharey=True)
for ax, (det, title) in zip(axes, {"activation distance": "Activation distance", "probe distance (published)": "Probe distance", "low confidence": "Low confidence"}.items()):
    style(ax, [NAMES[t] for t in tasks])
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    for y, t in enumerate(tasks):
        for version, color, size, face in (("original", CLEAN, 11, "none"), ("quirky", FAULTY, 5.5, FAULTY)):
            r = d[(d.task == t) & (d.version == version) & (d.detector == det)]
            if len(r):
                r = r.iloc[0]
                ax.plot([r.lo, r.hi], [y, y], color=color, lw=1.5, zorder=2)
                ax.plot(r.auc, y, "o", ms=size, mfc=face, mec=color, mew=2, zorder=3, label={"original": "Original model, no quirk", "quirky": "Quirky model"}[version] if y == 0 else None)
            elif version == "quirky":
                ax.text(.52, y, "cannot be fitted", color=GREY, fontsize=8, va="center", backgroundcolor="white")
fig.suptitle("The two distance detectors score about as high when there is no quirk to find", x=.01, y=.995, ha="left", fontsize=13, weight="bold")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0, .945), borderaxespad=0, handletextpad=.2)
fig.supxlabel("AUROC, Bob's hard questions against Alice's. Lines are 95% intervals.", fontsize=9, color=GREY)
fig.tight_layout(rect=(0, 0, 1, .93))
fig.savefig("figure1.png", dpi=200)
