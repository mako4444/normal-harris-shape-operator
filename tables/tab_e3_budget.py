"""Table of Experiment 3, view budget (tab:c3-e3-budget).

    python -m tables.tab_e3_budget --analytic outputs/e3_budget_analytic/e3_budget_analytic.csv \
        --shapenet outputs/e3_budget_shapenet/e3_budget_shapenet.csv
"""
import argparse
from pathlib import Path

import pandas as pd

ANALYTIC = [("ellipsoid", "Ellipsoid"), ("superquadric", "Superquadric"), ("torus", "Torus")]
SHAPENET = [("airplane", "Airplane"), ("car", "Car"), ("lamp", "Lamp"), ("chair", "Chair"), ("table", "Table")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analytic", default="outputs/e3_budget_analytic/e3_budget_analytic.csv")
    ap.add_argument("--shapenet", default="outputs/e3_budget_shapenet/e3_budget_shapenet.csv")
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    a = pd.read_csv(args.analytic).set_index("surface")
    s = pd.read_csv(args.shapenet).set_index("category")
    L = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcc@{\hspace{12pt}}lccc@{}}", r"\toprule",
         r"Surface & Var.\ ratio & $>10\%$ & Category & Rel.\ var. & $>10\%$ & Views \\", r"\midrule"]
    for i, (cat, cname) in enumerate(SHAPENET):
        if i < len(ANALYTIC):
            k, name = ANALYTIC[i]
            left = f"{name} & {a.loc[k, 'var_ratio_med']:.3f} & {a.loc[k, 'L17_frac_gt10']:.3f}"
        else:
            left = " & & "
        right = (f"{cname} & {s.loc[cat, 'relvar_top50']:.3f} & {s.loc[cat, 'L17_frac_gt10']:.3f} & "
                 f"{s.loc[cat, 'views_rule']:.0f}")
        L.append(f"{left} & {right} " + r"\\")
    L += [r"\bottomrule", r"\end{tabular*}"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tab_e3_budget.tex").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print("fraction > 10% with 35 views (analytic):", a["L35_frac_gt10"].round(3).to_dict())


if __name__ == "__main__":
    main()
