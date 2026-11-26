"""Table of Experiment 3, training targets (tab:c3-e3-targets): mean and standard deviation over three seeds.

    python -m tables.tab_e3_targets --runs outputs/e3_train
"""
import argparse
import json
from pathlib import Path

import numpy as np

ARCH = ["dgcnn", "pointnet2"]
ROWS = [("All views", "full", 0, 256), ("Fixed", "fixed", 32, 32), ("Fixed", "fixed", 16, 16),
        ("Redrawn", "resample", 16, 16), ("Fixed", "fixed", 8, 8), ("Redrawn", "resample", 8, 8),
        ("Fixed", "fixed", 4, 4), ("Redrawn", "resample", 4, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/e3_train")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    res = {}
    for f in Path(args.runs).glob("*/*/result.json"):
        r = json.loads(f.read_text())
        res.setdefault((r["arch"], r["mode"], r["L"]), []).append((r["test_spearman"], r["test_repeatability"]))
    stats = {k: (np.array(v).mean(0), np.array(v).std(0)) for k, v in res.items()}
    L = [r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccc@{}}", r"\toprule",
         r"& & \multicolumn{2}{c}{DGCNN} & \multicolumn{2}{c}{PointNet++} \\",
         r"\cmidrule(lr){3-4}\cmidrule(l){5-6}",
         r"Target & $L$ & $\rho_s$ & Rep. & $\rho_s$ & Rep. \\", r"\midrule"]
    for name, mode, l, shown in ROWS:
        cells = []
        for a in ARCH:
            m, s = stats[(a, mode, l)]
            for j in range(2):
                txt = f"{m[j]:.3f}"
                if mode == "resample" and m[j] > stats[(a, "fixed", l)][0][j]:
                    txt = rf"\textbf{{{txt}}}"
                cells.append(txt + rf"\,{{\scriptsize$\pm${s[j]:.3f}}}")
        L.append(f"{name} & {shown} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_e3_targets.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
