"""Table of Experiment 2 (tab:c3-e2).

    python -m tables.tab_e2 --results outputs/e2/e2_results.csv \
        --superpoint outputs/e2_superpoint/e2_superpoint_results.csv
"""
import argparse
from pathlib import Path

import pandas as pd

SURF = ["ellipsoid", "superquadric", "torus"]
ROWS = [  # (label, relaxed assumption or equation, setting, response, has a ratio, rank column)
    (r"Ideal", "--", "ideal", "trace", True, "spearman"),
    (r"Perspective, $d=3$", "A1", "perspective d=3", "trace", True, "spearman"),
    (r"Perspective, $d=1.5$", "A1", "perspective d=1.5", "trace", True, "spearman"),
    (r"Upper hemisphere", "A2", "upper hemisphere", "trace", True, "spearman"),
    (r"Three rings", "A2", "three rings", "trace", True, "spearman"),
    (r"One ring at $30^\circ$", "A2", "one ring at 30 deg", "trace", True, "spearman"),
    (r"Pixel-length gradients", "A4", "pixel-length gradients", "trace", True, "spearman"),
    (r"Area-weighted views", r"Eq.~\ref{eq:c3-rho-L}", "area-weighted views", "trace", True, "spearman"),
    (r"Three channels$^{\dagger}$", "A3", "three channels", "trace", True, "spearman"),
    (r"Determinant$^{\ddagger}$", "A3", "determinant", "det", True, "spearman_K2"),
    (r"Harris, $\alpha_H=0.04$", "A3", "harris k=0.04", "harris", False, "spearman"),
]


def fmt(v):
    s = f"{v:.3f}"
    return f"${s}$" if v < 0 else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/e2/e2_results.csv")
    ap.add_argument("--superpoint", default="outputs/e2_superpoint/e2_superpoint_results.csv")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    d = pd.read_csv(args.results)
    sp = pd.read_csv(args.superpoint)
    L = [r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccccc@{}}", r"\toprule",
         r"& & \multicolumn{3}{c}{Ratio to prediction} & \multicolumn{3}{c}{$\rho_s$} \\",
         r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
         r"Setting & Relaxes & E & S & T & E & S & T \\", r"\midrule"]
    for label, relax, setting, resp, has_ratio, rank in ROWS:
        g = d[(d.setting == setting) & (d.response == resp)].set_index("surface")
        ratio = [f"{g.loc[s, 'ratio_pred']:.3f}" if has_ratio else "--" for s in SURF]
        rs = [fmt(g.loc[s, rank]) for s in SURF]
        L.append(label + " & " + relax + " & " + " & ".join(ratio + rs) + r" \\")
    g = sp[sp.response == "superpoint_gray"].set_index("surface")
    L.append(r"SuperPoint$^{\S}$ & A3 & -- & -- & -- & " + " & ".join(fmt(g.loc[s, "spearman"]) for s in SURF) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_e2.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
