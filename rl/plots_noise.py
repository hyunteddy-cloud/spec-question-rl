"""사용자 오류율(noise)별 실험 결과를 모아 그림과 표를 만든다.

    python rl/plots_noise.py --glob 'runs/rl/noise_*/results.jsonl' --out runs/rl/noise_figures

폴더 이름 noise_<모델>_<오류율> 에서 모델 이름을 읽고, 오류율은 결과 행의 noise 값을 쓴다.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np

import plots
from plots import COLOR, INK, INK2, LABEL, RL, RULES, S, ci, md_table, plt, style, write_csv


MODEL_NAMES = {"qwen": "Qwen3-Coder-30B", "claude-haiku-5-5": "Claude Haiku", "claude-sonnet-5-5": "Claude Sonnet"}
MODEL_ORDER = ["qwen", "claude-haiku-5-5", "claude-sonnet-5-5"]


def load_runs(pattern: str, c: float):
    """vals[모델][(방법, noise)][seed] = 평가 문제 결과 행."""
    vals = defaultdict(lambda: defaultdict(dict))
    for path in sorted(glob.glob(pattern)):
        m = re.search(r"noise_(.+)_[0-9.]+$", os.path.basename(os.path.dirname(path)))
        if not m:
            continue
        model = m.group(1)
        for r in plots.read_jsonl(path):
            if r.get("split") != "test" or r["kind"] not in ("agent", "baseline") or abs(r["c"] - c) > 1e-12:
                continue
            if r["kind"] == "agent" and r["mode"] != "c":
                continue
            vals[model][(r["method"], r["noise"])][r["seed"]] = r
    return vals


def stat(d: dict, key: str, ref: dict | None = None):
    seeds = sorted(d)
    if ref is not None:
        seeds = [s for s in seeds if s in ref]
        return ci([ref[s]["return"] - d[s]["return"] for s in seeds])
    return ci([d[s][key] for s in seeds])


def fig_noise(vals, metric: str, ylabel: str, ttl: str, fname: str, out: str) -> None:
    models = sorted(vals, key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else 99, m))
    fig, axes = plt.subplots(1, len(models), figsize=(12.5, 7.0), squeeze=False, sharey=(metric != "return"))
    for k, (ax, model) in enumerate(zip(axes[0], models)):
        v = vals[model]
        noises = sorted({n for (_, n) in v})
        methods = RL + RULES + ["dp_optimal", "oracle"]
        for m in methods:
            xs, mu, hw = [], [], []
            for n in noises:
                d = v.get((m, n))
                if not d:
                    continue
                ref = v.get(("dp_optimal", n)) if metric == "regret" else None
                if metric == "regret" and m == "dp_optimal":
                    continue
                s = stat(d, metric, ref)
                xs.append(n)
                mu.append(s[0])
                hw.append(s[1])
            if not xs:
                continue
            if m in COLOR:
                kw = {"color": COLOR[m], "linestyle": "-" if m in RL else "--", "marker": "o", "markersize": 6}
            else:
                kw = {"color": INK if m == "dp_optimal" else INK2, "linestyle": "-" if m == "dp_optimal" else ":",
                      "marker": "s", "markersize": 5}
            ax.errorbar(xs, mu, yerr=hw, capsize=3, label=LABEL[m], **kw)
        if metric == "regret":
            ax.axhline(0, color=INK, linewidth=1)
        ax.set_xticks(noises)
        ax.set_xticklabels([f"{n:g}" for n in noises])
        style(ax, "User error rate ε" if k == len(models) // 2 else "", ylabel if k == 0 else "")
        ax.set_title(MODEL_NAMES.get(model, model), loc="left", color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4, fontsize=S["small"])
    fig.suptitle(ttl, x=0.01, ha="left", color=INK, fontsize=S["base"])
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname))
    plt.close(fig)


def table(vals) -> list[dict]:
    rows = []
    for model in sorted(vals):
        v = vals[model]
        for n in sorted({n for (_, n) in v}):
            ref = v.get(("dp_optimal", n), {})
            never = v.get(("never", n), {})
            for m in RL + RULES + ["dp_optimal", "oracle"]:
                d = v.get((m, n))
                if not d:
                    continue
                row = {"model": model, "noise": n, "method": LABEL[m], "n_seeds": len(d),
                       "return": stat(d, "return"), "asks": stat(d, "asks")}
                if m != "dp_optimal" and ref:
                    row["regret"] = stat(d, "return", ref)
                if m == "dp_optimal" and never:
                    row["value_of_asking"] = ci([d[s]["return"] - never[s]["return"] for s in d if s in never])
                rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True, help="결과 파일 패턴, 예: 'runs/rl/noise_*/results.jsonl'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--c", type=float, default=0.05)
    ap.add_argument("--size", choices=sorted(plots.SIZES), default="slide")
    args = ap.parse_args()
    plots.setup(args.size)
    os.makedirs(args.out, exist_ok=True)
    vals = load_runs(args.glob, args.c)
    if not vals:
        raise SystemExit("결과를 찾지 못했습니다. --glob 경로를 확인하세요.")
    fig_noise(vals, "return", "Expected return (test tasks)",
              f"Return by user error rate (c = {args.c}); mean ± 95% CI", "fig_noise_return.png", args.out)
    fig_noise(vals, "regret", "Regret vs DP optimum",
              f"Regret by user error rate (c = {args.c}); lower is better", "fig_noise_regret.png", args.out)
    fig_noise(vals, "asks", "Questions per episode",
              f"Questions asked by user error rate (c = {args.c})", "fig_noise_asks.png", args.out)
    t = table(vals)
    cols = ["model", "noise", "method", "n_seeds", "return", "asks", "regret", "value_of_asking"]
    with open(os.path.join(args.out, "tables_noise.md"), "w", encoding="utf-8") as f:
        f.write(f"# 사용자 오류율별 결과 (평가 문제, c = {args.c}, 평균 ± 95% CI)\n\n"
                "value_of_asking = DP 최적해 - 안 물음 (질문의 가치)\n\n" + md_table(t, cols) + "\n")
    write_csv(os.path.join(args.out, "table_noise.csv"), [{k: r.get(k, "") for k in cols} for r in t])
    print("만든 파일:", ", ".join(sorted(os.listdir(args.out))))


if __name__ == "__main__":
    main()
