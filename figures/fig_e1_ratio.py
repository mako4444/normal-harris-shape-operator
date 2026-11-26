"""Figure of Experiment 1 (e1_ratio): median ratio against the number of views and the resolution.

    python -m figures.fig_e1_ratio --results outputs/e1/e1_results.csv
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["sphere", "ellipsoid", "superquadric", "torus"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/e1/e1_results.csv")
    ap.add_argument("--out", default="outputs/figures")
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(args.results)) if r["renderer"] == "smooth"]
    const = float(rows[0]["const"])
    fixed_res = max(set(int(r["res"]) for r in rows), key=lambda R: sum(int(r["res"]) == R for r in rows))
    fixed_L = max(set(int(r["L"]) for r in rows), key=lambda L: sum(int(r["L"]) == L for r in rows))
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.1), sharey=True)
    for name in ORDER:
        rv = sorted((int(r["L"]), float(r["ratio_med"])) for r in rows
                    if r["surface"] == name and int(r["res"]) == fixed_res)
        rr = sorted((int(r["res"]), float(r["ratio_med"])) for r in rows
                    if r["surface"] == name and int(r["L"]) == fixed_L)
        style = dict(marker="o", ms=3, lw=1.2, ls="--" if name == "torus" else "-")
        ax[0].plot(*zip(*rv), label=name, **style)
        ax[1].plot(*zip(*rr), label=name, **style)
    for a, xl, ticks in ((ax[0], f"views $L$ (resolution {fixed_res})", sorted({int(r['L']) for r in rows})),
                         (ax[1], f"resolution (px, $L={fixed_L}$)", sorted({int(r['res']) for r in rows}))):
        a.axhline(const, color="k", lw=0.8, ls=":")
        a.set_xscale("log")
        a.set_xticks(ticks)
        a.set_xticklabels([str(t) for t in ticks])
        a.minorticks_off()
        a.set_xlabel(xl)
    ax[0].set_ylabel(r"median $\rho_L/(\kappa_1^2+\kappa_2^2)$")
    ax[1].text(ax[1].get_xlim()[1], const, f" {const:.3f}", va="center", ha="left", fontsize=7)
    ax[0].legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "e1_ratio.pdf", bbox_inches="tight")
    print("wrote", out / "e1_ratio.pdf")


if __name__ == "__main__":
    main()
