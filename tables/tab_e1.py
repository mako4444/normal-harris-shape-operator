"""Table of Experiment 1 (tab:c3-e1).

    python -m tables.tab_e1 --results outputs/e1/e1_results.csv
"""
import argparse
from pathlib import Path

import pandas as pd

NAMES = {"sphere": "Sphere", "ellipsoid": "Ellipsoid", "superquadric": "Superquadric", "torus": "Torus"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/e1/e1_results.csv")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    d = pd.read_csv(args.results)
    t = d[(d.renderer == "smooth") & (d.L == 200)]
    ratio = t[t.res == 1024].set_index("surface").ratio_med
    rs = t[t.res == 512].set_index("surface").spearman
    flat = d[d.renderer == "flat"].set_index("surface").spearman
    L = [r"\begin{tabular*}{0.75\textwidth}{@{\extracolsep{\fill}}lccc@{}}", r"\toprule",
         r"Surface & Ratio & $\rho_s$ & $\rho_s$, flat normals \\", r"\midrule"]
    for k, name in NAMES.items():
        if pd.isna(rs[k]):
            cells = ["--", "--"]
        else:
            ours = f"{rs[k]:.3f}"
            cells = [rf"\textbf{{{ours}}}" if rs[k] > flat[k] else ours, f"{flat[k]:.3f}"]
        L.append(f"{name} & {ratio[k]:.3f} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_e1.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
