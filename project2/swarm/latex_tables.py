"""Write the LaTeX tables of the report from summary.json (python -m swarm.latex_tables figs report_dir)."""
import json
import sys

SHORT = {"static": "Static", "scratch": "Scratch", "finetune": "Fine-tune", "cl": "\\textbf{Ours}",
         "cl_nomem": "$-$memory", "cl_nopred": "$-$predictor", "cl_noprice": "$-$price"}
LOWER = {"Forgetting F (snapshots)", "Routine delay T0 (s)", "Recovery eps → T1", "Recovery eps → T1 again",
         "Recovery eps → T3", "Crit. delay T3 (s)", "Energy kJ/UAV-epoch T3"}
LABEL = {"→": "$\\to$", "±": "$\\pm$"}


def tex(s):
    for a, b in LABEL.items():
        s = s.replace(a, b)
    return s.replace("%", "\\%")


def fmt(v, d=2):
    m, c = v
    if m != m:
        return "--"
    if abs(m) >= 10:
        return f"{m:.1f}\\,{{\\scriptsize$\\pm${c:.1f}}}"
    return f"{m:.{d}f}\\,{{\\scriptsize$\\pm${c:.{d}f}}}"


def table(T, rows, methods, path, caption, label):
    with open(path, "w") as f:
        f.write("\\begin{table}[ht]\n\\centering\\small\n\\setlength{\\tabcolsep}{4pt}\n")
        f.write("\\begin{tabular}{@{}l" + "r" * len(methods) + "@{}}\n\\toprule\n")
        f.write("Metric & " + " & ".join(SHORT[m] for m in methods) + "\\\\\n\\midrule\n")
        for r in rows:
            if r is None:
                f.write("\\midrule\n")
                continue
            vals = [T[r][m] for m in methods]
            ok = [v[0] for v in vals if v[0] == v[0]]
            best = (min(ok) if r in LOWER else max(ok)) if ok else None
            cells = []
            for v in vals:
                s = fmt(v)
                if best is not None and v[0] == best and len(ok) > 1:
                    s = "\\underline{" + s + "}"
                cells.append(s)
            f.write(tex(r) + " & " + " & ".join(cells) + "\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.write(f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n")


def tests(S, path, keys, others):
    with open(path, "w") as f:
        f.write("\\begin{table}[ht]\n\\centering\\small\n\\begin{tabular}{@{}l" + "l" * len(others) + "@{}}\n\\toprule\n")
        f.write("Ours vs. & " + " & ".join(SHORT[o].replace("\\textbf{", "").replace("}", "") for o in others) + "\\\\\n\\midrule\n")
        for k in keys:
            cells = []
            for o in others:
                t = S["tests"][k].get(f"cl vs {o}")
                if not t or t["n"] < 3:
                    cells.append("--")
                    continue
                p = t["p"]
                ps = "<0.001" if p < 0.001 else f"{p:.3f}"
                star = "$^{*}$" if p < 0.05 else ""
                w = t.get("lower", 0) if k in LOWER else t["wins"]
                cells.append(f"{t['diff']:+.3f} ({ps}){star}, {w}/{t['n']}")
            f.write(tex(k) + " & " + " & ".join(cells) + "\\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\caption{Paired comparison over seeds: mean difference ours $-$ other "
                "(paired $t$-test $p$; $^{*}$ $p<0.05$), and the number of seeds in which ours is better. For recovery "
                "episodes a negative difference favours ours.}\n\\label{tab:tests}\n\\end{table}\n")


def main(fdir, odir):
    S = json.load(open(f"{fdir}/summary.json"))
    T = S["table"]
    main_m = [m for m in ("static", "scratch", "finetune", "cl") if m in T[next(iter(T))]]
    abl_m = [m for m in ("cl", "cl_nomem", "cl_nopred", "cl_noprice") if m in T[next(iter(T))]]
    rows = ["T0 settled WDR", "T1 first 5 eps", "T1 settled", "T2 settled", "T1 again, first 5 eps", "T3 first 5 eps",
            "T3 last 20 eps", None, "Final T0", "Final T1", "Final T2", "Final T3", "Held-out T4", None,
            "Final T1, 50% msg loss", "Final T3, 50% msg loss", "Held-out T4, 50% msg loss", None,
            "Forgetting F (snapshots)", "Recovery eps → T1", "Recovery eps → T1 again", "Recovery eps → T3", None,
            "Routine delay T0 (s)", "Energy kJ/UAV-epoch T3", "Move-energy share T3"]
    n = len(S["seeds"].get("cl", []))
    table(T, rows, main_m, f"{odir}/tab_main.tex",
          f"Main results, mean $\\pm$ 95\\% CI over {n} seeds. Live rows are training episodes with learning on "
          "(sampled actions); ``Final'' rows are 10 greedy evaluation sorties of the final policy. Best value underlined.",
          "tab:main")
    if len(abl_m) > 1:
        rows_a = ["T1 again, first 5 eps", "T3 first 5 eps", "T3 last 20 eps", "Final T1", "Final T3", "Held-out T4",
                  "Forgetting F (snapshots)", "Recovery eps → T1 again", "Recovery eps → T3", "Routine delay T0 (s)"]
        table(T, rows_a, abl_m, f"{odir}/tab_abl.tex",
              "Ablations: each removes one part of the method and keeps the others (mean $\\pm$ 95\\% CI).", "tab:abl")
    keys = ["T1 again, first 5 eps", "Final T1", "T3 last 20 eps", "Final T3", "Held-out T4", "Held-out T4, 50% msg loss",
            "Recovery eps → T3"]
    tests(S, f"{odir}/tab_tests.tex", keys, [m for m in ("static", "scratch", "finetune") if m in main_m])
    if len(abl_m) > 1:
        S2 = dict(S)
        tests(S2, f"{odir}/tab_tests_abl.tex", keys, [m for m in abl_m if m != "cl"])
        txt = open(f"{odir}/tab_tests_abl.tex").read().replace("tab:tests", "tab:tests_abl")
        open(f"{odir}/tab_tests_abl.tex", "w").write(txt)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
