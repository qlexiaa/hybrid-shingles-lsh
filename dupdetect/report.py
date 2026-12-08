"""Summaries and figures from results/runs_<representation>.csv.

python -m dupdetect.report --results results --figures paper/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LABELS = {"hybrid": "Hybrid shingles (ours)", "msmp": "Title model words (MSMP)", "msmp_plus": "Title + KV model words (MSMP+)"}
STYLE = {  # validated categorical slots 1-3; marker + dash give a second, colour-free channel
    "hybrid": dict(color="#257de0", marker="o", linestyle="-"),
    "msmp": dict(color="#f47230", marker="s", linestyle="--"),
    "msmp_plus": dict(color="#00b894", marker="^", linestyle=":"),
}
METRICS = [("PQ", "Pair quality"), ("PC", "Pair completeness"), ("F1star", "F1*"), ("F1", "F1")]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["representation", "bands", "rows"]
    cols = ["fraction", "comparisons", "PQ", "PC", "F1star", "precision", "recall", "F1", "lsh_seconds", "classify_seconds"]
    g = df.groupby(keys)[cols]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).reset_index()
    return out.sort_values(["representation", "fraction_mean"])


def plot_curves(summary: pd.DataFrame, path: Path) -> None:
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.labelcolor": "#222222",
                         "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, axes = plt.subplots(2, 2, figsize=(4.8, 2.35), sharex=True)
    for ax, (m, title) in zip(axes.ravel(), METRICS):
        for rep in [r for r in STYLE if r in set(summary.representation)]:
            s = summary[(summary.representation == rep) & (summary.rows > 0)]
            ax.plot(s.fraction_mean, s[f"{m}_mean"], lw=1.2, ms=2.8, label=LABELS[rep], **STYLE[rep])
        ax.set_xscale("log")
        ax.set_xlim(5e-5, 1.3)
        ax.set_ylim(0, 1.0 if m != "PQ" else None)
        ax.set_title(title, fontsize=8, loc="left", color="#222222")
        ax.grid(True, color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("Fraction of comparisons (log scale)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=0.8)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


ABLATION = {  # label -> (shingle function name, style); validated categorical slots 1, 4-7
    "Hybrid q=3 (ours)": dict(color="#257de0", marker="o", linestyle="-"),
    "Hybrid q=4": dict(color="#6a4ce2", marker="v", linestyle="-."),
    "+ stop words": dict(color="#008a17", marker="D", linestyle="--"),
    "Codes only": dict(color="#f2a600", marker="s", linestyle=":"),
    "Words only": dict(color="#ee7fac", marker="^", linestyle=(0, (5, 1, 1, 1))),
}
COEF_LABELS = {
    "code_missing": "a title has no code", "code_qgram_jacc": "code 3-gram Jaccard",
    "brand_same": "same brand", "kv_value_jacc": "key-value Jaccard", "desc_jacc": "title-word Jaccard",
    "shared_code": "identical code", "refresh_diff": "refresh-rate conflict", "res_diff": "resolution conflict",
    "brand_diff": "brand conflict", "minhash_sim": "minhash similarity", "size_diff": "size conflict",
    "same_shop": "same shop",
}


def _ablation_sets(products):
    from .clean import clean_title
    from .representations import STOP_WORDS, char_qgrams, descriptive_tokens, hybrid_shingles, model_codes

    return {
        "Hybrid q=3 (ours)": [hybrid_shingles(p) for p in products],
        "Hybrid q=4": [hybrid_shingles(p, q=4) for p in products],
        "+ stop words": [hybrid_shingles(p) | {"w:" + t for t in clean_title(p.title).split() if t in STOP_WORDS}
                                for p in products],
        "Codes only": [{"c:" + g for c in model_codes(p.title) for g in char_qgrams(c, 3)} for p in products],
        "Words only": [{"w:" + t for t in descriptive_tokens(p.title)} for p in products],
    }


def plot_intuition(data_path: str, results: Path, path: Path, rows_for_coef: int = 5, n_hashes: int = 720) -> dict:
    """Figure 2: why the representation and the band settings work. Returns the numbers quoted in the paper."""
    from .data import gold_pairs, load_products
    from .representation_analysis import exact_jaccard_upper_triangle

    products = load_products(data_path)
    n = len(products)
    gold = np.zeros((n, n), dtype=bool)
    for a, b in gold_pairs(products):
        gold[a, b] = True
    g = gold[np.triu_indices(n, 1)]
    sets = _ablation_sets(products)
    J = exact_jaccard_upper_triangle(sets["Hybrid q=3 (ours)"])

    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.labelcolor": "#222222",
                         "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.75))
    (ax_a, ax_b), (ax_c, ax_d) = axes
    thresholds = {r: (1 / (n_hashes // r)) ** (1 / r) for r in (3, 5, 8, 16)}

    # (a) similarity of duplicate vs non-duplicate pairs, share of each class per bin
    bins = np.linspace(0, 1, 21)
    for mask, label, color, fill in [(~g, "non-duplicates", "#777777", 0.25), (g, "duplicates", "#257de0", 0.35)]:
        h, _ = np.histogram(J[mask], bins=bins)
        share = np.maximum(h / mask.sum(), 1e-7)
        ax_a.stairs(share, bins, color=color, lw=1.1, fill=False, label=label)
        ax_a.stairs(share, bins, color=color, alpha=fill, fill=True, baseline=1e-7)
    ax_a.set_yscale("log")
    ax_a.set_ylim(1e-6, 300)
    ax_a.set_yticks([1e-6, 1e-4, 1e-2, 1])
    for r in (5, 8):
        ax_a.vlines(thresholds[r], 1e-6, 1.0, color="#222222", lw=0.7, ls="--")
        ax_a.text(thresholds[r] + 0.015, 3e-6, f"$t_{{r={r}}}$", fontsize=6.5, color="#222222")
    ax_a.set_xlabel("Jaccard similarity of the pair")
    ax_a.set_ylabel("Share of pairs")
    ax_a.legend(frameon=False, fontsize=6.3, loc="upper right", ncol=2, handlelength=1.2, columnspacing=0.8)
    ax_a.set_title("(a) Who is similar to whom", fontsize=7.5, loc="left")

    # (b) LSH S-curves: probability of becoming a candidate
    s = np.linspace(0, 1, 400)
    ramp = {3: "#a9cbf2", 5: "#5f9fe8", 8: "#257de0", 16: "#163f73"}  # one hue, light -> dark with r
    for r, col in ramp.items():
        b = n_hashes // r
        ax_b.plot(s, 1 - (1 - s**r) ** b, color=col, lw=1.3)
        ax_b.text(thresholds[r], 1.06, f"r={r}", fontsize=6.3, color="#222222", ha="center")
    ax_b.set_ylim(-0.03, 1.16)
    ax_b.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_xlabel("Jaccard similarity $s$")
    ax_b.set_ylabel("P(candidate pair)")
    ax_b.set_title(r"(b) Banding: $1-(1-s^r)^b$", fontsize=7.5, loc="left")

    # (c) ablation on exact Jaccard: pair completeness against fraction of pairs compared
    grid = np.unique(np.round(np.logspace(np.log10(10), np.log10(len(g)), 120)).astype(int))
    ablation = {}
    for label, sty in ABLATION.items():
        Jv = J if label.startswith("Hybrid q=3") else exact_jaccard_upper_triangle(sets[label])
        found = np.cumsum(g[np.argsort(-Jv, kind="stable")])
        pc = found[grid - 1] / g.sum()
        ax_c.plot(grid / len(g), pc, lw=1.1, ms=2.2, markevery=12, label=label, **sty)
        k = int(np.searchsorted(found, 0.9 * g.sum()))
        ablation[label] = (k + 1) / len(g)
    ax_c.set_xscale("log")
    ax_c.set_xlim(1e-5, 1)
    ax_c.set_ylim(0, 1.02)
    ax_c.set_xlabel("Fraction of pairs compared (log scale)")
    ax_c.set_ylabel("Pair completeness")
    ax_c.legend(frameon=False, fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=3,
                handlelength=2.0, columnspacing=1.0)
    ax_c.set_title("(c) Which parts of the representation matter", fontsize=7.5, loc="left")

    # (d) standardised logistic-regression coefficients at r = rows_for_coef, mean +- sd over bootstraps
    coef = pd.read_csv(results / f"classifier_hybrid_r{rows_for_coef}.csv")
    stats = coef[list(COEF_LABELS)].agg(["mean", "std"]).T.sort_values("mean")
    y = np.arange(len(stats))
    ax_d.barh(y, stats["mean"], xerr=stats["std"], color="#6b6b6b", height=0.62,
              error_kw=dict(lw=0.7, capsize=1.5, ecolor="#222222"))
    ax_d.axvline(0, color="#222222", lw=0.7)
    ax_d.set_yticks(y, [COEF_LABELS[k] for k in stats.index], fontsize=6.3)
    ax_d.set_xlabel("Standardised coefficient")
    ax_d.set_title(f"(d) What the classifier uses ($r={rows_for_coef}$)", fontsize=7.5, loc="left")

    for ax in axes.ravel():
        ax.grid(True, color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    fig.tight_layout(h_pad=1.6, w_pad=1.0)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    d, nd = J[g], J[~g]
    return {
        "dup_median": float(np.median(d)), "dup_q25": float(np.quantile(d, 0.25)),
        "nondup_positive": float(np.mean(nd > 0)), "nondup_p99": float(np.quantile(nd, 0.99)),
        "nondup_p999": float(np.quantile(nd, 0.999)), "thresholds": thresholds,
        "fraction_for_pc90": ablation, "mean_threshold": float(coef.threshold.mean()),
        "dup_share_candidates": float((coef.n_dup_candidates / coef.n_candidates).mean()),
    }


def fraction_for_pc(df: pd.DataFrame, target: float) -> pd.DataFrame:
    """Smallest mean fraction of comparisons at which mean PC reaches `target`, per representation."""
    s = summarise(df)
    s = s[s.rows > 0]
    rows = []
    for rep, g in s.groupby("representation"):
        ok = g[g.PC_mean >= target]
        best = ok.loc[ok.fraction_mean.idxmin()] if len(ok) else None
        rows.append({"representation": rep, "target_PC": target,
                     "fraction": None if best is None else best.fraction_mean,
                     "bands": None if best is None else int(best.bands), "rows": None if best is None else int(best.rows),
                     "PQ": None if best is None else best.PQ_mean, "F1": None if best is None else best.F1_mean})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="paper/figures")
    ap.add_argument("--data", default="data/TVs-all-merged.json")
    a = ap.parse_args()
    res, fig = Path(a.results), Path(a.figures)
    fig.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(f) for f in sorted(res.glob("runs_*.csv"))], ignore_index=True)
    summary = summarise(df)
    summary.to_csv(res / "summary_by_setting.csv", index=False)
    pd.concat([fraction_for_pc(df, t) for t in (0.8, 0.9, 0.95)]).to_csv(res / "fraction_for_pc.csv", index=False)
    plot_curves(summary, fig / "curves.pdf")
    if (res / "classifier_hybrid_r5.csv").exists():  # written by python -m dupdetect.inspect_classifier
        facts = plot_intuition(a.data, res, fig / "intuition.pdf")
        pd.Series({k: v for k, v in facts.items() if not isinstance(v, dict)}).to_csv(res / "intuition_facts.csv")
        print(facts)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
