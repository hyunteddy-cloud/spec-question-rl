"""다른 LLM으로 옮긴 정책 비교: 원 점수 vs 백분위로 바꾼 점수.

    python rl/transfer_report.py --raw runs/rl/qwen/results.jsonl --rank runs/rl/transfer_rank/results.jsonl \
        --instances qwen=runs/full/instances_qwen.json \
        --instances haiku=runs/full/instances_claude-haiku-5-5.json \
        --instances sonnet=runs/full/instances_claude-sonnet-5-5.json \
        --out runs/rl/transfer_figures

두 실행은 seed가 같으면 문제 분할도 같으므로 seed끼리 짝지어 차이를 잰다.
regret 기준은 각 실행에서 옮겨 간 LLM 데이터로 다시 푼 DP(dp_optimal_refit)다.
"""
from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np

import plots
from data import TYPES, load, rank_normalize
from plots import COLOR, INK, INK2, LABEL, RL, SLOTS, ci, md_table, plt, style, write_csv

METHODS = RL + ["threshold", "voi", "dp_optimal"]
SHORT = {"qlearning": "Q-learn.", "esarsa": "E-SARSA", "dqn": "DQN", "reinforce": "REINF.",
         "threshold": "Threshold", "voi": "VOI", "dp_optimal": "DP"}
TARGET_NAMES = {"haiku": "Claude Haiku", "sonnet": "Claude Sonnet"}


def load_run(path: str):
    """vals[split][(방법, c)][seed] = 결과 행. 에이전트는 c 곡선 실험(기본 설정)만."""
    vals = defaultdict(lambda: defaultdict(dict))
    for r in plots.read_jsonl(path):
        if r["kind"] not in ("agent", "baseline") or "split" not in r:
            continue
        if r["kind"] == "agent" and r["mode"] != "c":
            continue
        vals[r["split"]][(r["method"], r["c"])][r["seed"]] = r
    return vals


def paired(a: dict, b: dict) -> tuple[float, float] | None:
    """seed끼리 짝지은 b - a의 평균과 95% CI."""
    seeds = [s for s in a if s in b]
    return ci([b[s]["return"] - a[s]["return"] for s in seeds]) if seeds else None


def regret(d: dict, ref: dict) -> tuple[float, float] | None:
    seeds = [s for s in d if s in ref]
    return ci([ref[s]["return"] - d[s]["return"] for s in seeds]) if seeds else None


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """결함 있는 명세의 점수가 없는 명세보다 높을 확률(같으면 0.5)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def score_table(instances: dict) -> list[dict]:
    """모델별, 결함 종류별 점수 분포와 구분력. 백분위 열은 그 모델 사례 전체 안에서의 순위."""
    rows = []
    for name, inst in instances.items():
        ranked = rank_normalize(inst, inst)
        for j, t in enumerate(TYPES):
            has = np.array([t in x["defects"] for x in inst])
            raw = np.array([x["scores"][j] for x in inst], dtype=float)
            pct = np.array([x["scores"][j] for x in ranked], dtype=float)
            rows.append({
                "model": name, "type": t, "n_defect": int(has.sum()), "n_clean": int((~has).sum()),
                "raw_clean": f"{raw[~has].mean():.1f}", "raw_defect": f"{raw[has].mean():.1f}",
                "pct_clean": f"{pct[~has].mean():.1f}", "pct_defect": f"{pct[has].mean():.1f}",
                "auc": f"{auc(raw[has], raw[~has]):.3f}",
            })
    return rows


def compare_rows(raw, rank, split: str, cs: list[float]) -> list[dict]:
    out = []
    for c in cs:
        ref_raw = raw[split].get(("dp_optimal_refit", c), {})
        ref_rank = rank[split].get(("dp_optimal_refit", c), {})
        for m in METHODS + ["dp_optimal_refit", "oracle"]:
            a, b = raw[split].get((m, c)), rank[split].get((m, c))
            if not a or not b:
                continue
            row = {"split": split.split(":", 1)[-1], "c": c, "method": LABEL[m],
                   "raw_return": ci([a[s]["return"] for s in sorted(a)]),
                   "rank_return": ci([b[s]["return"] for s in sorted(b)]),
                   "rank_minus_raw": paired(a, b)}
            if m in METHODS:
                if ref_raw:
                    row["raw_regret"] = regret(a, ref_raw)
                if ref_rank:
                    row["rank_regret"] = regret(b, ref_rank)
            out.append(row)
    return out


def fig_transfer(raw, rank, targets: list[str], c: float, out: str) -> None:
    fig, axes = plt.subplots(1, len(targets), figsize=(12.5, 6.8), squeeze=False, sharey=True)
    x = np.arange(len(METHODS))
    for k, (ax, t) in enumerate(zip(axes[0], targets)):
        split = f"transfer:{t}"
        for off, run, lab, kw in ((-0.15, raw, "Raw scores", {"color": INK2, "mfc": "white", "marker": "o"}),
                                  (0.15, rank, "Percentile scores", {"color": SLOTS[0], "marker": "o"})):
            mu, hw, xs = [], [], []
            for i, m in enumerate(METHODS):
                d = run[split].get((m, c))
                if d:
                    s = ci([d[q]["return"] for q in sorted(d)])
                    xs.append(i + off)
                    mu.append(s[0])
                    hw.append(s[1])
            ax.errorbar(xs, mu, yerr=hw, linestyle="none", markersize=9, capsize=3, label=lab, **kw)
        for run, ls, lab in ((raw, "-", "DP refit on target (raw)"), (rank, ":", "DP refit on target (percentile)")):
            d = run[split].get(("dp_optimal_refit", c))
            if d:
                ax.axhline(np.mean([d[q]["return"] for q in d]), color=INK, linestyle=ls, linewidth=1.5, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in METHODS], rotation=35, ha="right")
        style(ax, "", "Expected return (target test tasks)" if k == 0 else "")
        ax.set_title(f"Qwen → {TARGET_NAMES.get(t, t)}", loc="left", color=INK)
        ax.margins(x=0.04)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, fontsize=plots.S["small"])
    fig.suptitle(f"Policies trained on Qwen, evaluated on Claude (c = {c}); mean ± 95% CI",
                 x=0.01, ha="left", color=INK, fontsize=plots.S["base"])
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_transfer.png"))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="원 점수로 돌린 results.jsonl (--transfer 포함)")
    ap.add_argument("--rank", required=True, help="--score-norm rank 로 돌린 results.jsonl")
    ap.add_argument("--instances", action="append", default=[], metavar="이름=경로", help="점수 구분력 표용 사례 파일")
    ap.add_argument("--out", required=True)
    ap.add_argument("--c", type=float, default=0.05, help="그림에 쓸 c")
    ap.add_argument("--size", choices=sorted(plots.SIZES), default="slide")
    args = ap.parse_args()
    plots.setup(args.size)
    os.makedirs(args.out, exist_ok=True)
    raw, rank = load_run(args.raw), load_run(args.rank)
    targets = sorted(s.split(":", 1)[1] for s in rank if s.startswith("transfer:") and s in raw)
    if not targets:
        raise SystemExit("두 결과 파일에 공통된 transfer 결과가 없습니다.")
    cs = sorted({c for (_, c) in rank["test"]})

    md = ["# 다른 LLM으로 옮겨 평가: 원 점수 vs 백분위 점수 (평균 ± 95% CI, seed 단위)", "",
          "rank_minus_raw = 같은 seed끼리 짝지은 (백분위 - 원 점수). regret 기준 = 각 실행에서 다시 푼 DP.", ""]
    if args.instances:
        inst = {k: load(p) for k, p in (s.split("=", 1) for s in args.instances)}
        st = score_table(inst)
        md += ["## 의심 점수: 결함 없음/있음 평균과 구분력", "",
               "raw = 원 점수, pct = 그 모델 사례 안의 백분위. AUC는 순위로만 정해지므로 정규화해도 바뀌지 않는다.", "",
               md_table(st, list(st[0])), ""]
        write_csv(os.path.join(args.out, "table_scores.csv"), st)

    cols = ["c", "method", "raw_return", "rank_return", "rank_minus_raw", "raw_regret", "rank_regret"]
    all_rows = []
    for t in targets:
        rows = compare_rows(raw, rank, f"transfer:{t}", cs)
        all_rows += rows
        main_rows = [r for r in rows if abs(r["c"] - args.c) < 1e-12]
        md += [f"## Qwen → {TARGET_NAMES.get(t, t)} (c = {args.c})", "", md_table(main_rows, cols), ""]
    worst = []
    for t in targets:
        for m in METHODS:
            rs = [r for r in all_rows if r["split"] == t and r["method"] == LABEL[m] and "rank_regret" in r]
            raw_r = [r["raw_regret"][0] for r in rs if "raw_regret" in r]
            if rs and raw_r:
                worst.append({"target": t, "method": LABEL[m], "raw_worst_regret": f"{max(raw_r):.4f}",
                              "rank_worst_regret": f"{max(r['rank_regret'][0] for r in rs):.4f}"})
    if worst:
        md += [f"## c {len(cs)}개 중 최악의 regret", "", md_table(worst, list(worst[0])), ""]
    own = compare_rows(raw, rank, "test", cs)
    md += ["## 참고: Qwen 자신의 평가 문제 (정규화가 원래 성능을 해치지 않는지)", "",
           md_table([r for r in own if abs(r["c"] - args.c) < 1e-12], cols), ""]
    write_csv(os.path.join(args.out, "table_transfer.csv"), all_rows)
    with open(os.path.join(args.out, "tables_transfer.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    fig_transfer(raw, rank, targets, args.c, args.out)
    print("만든 파일:", ", ".join(sorted(os.listdir(args.out))))


if __name__ == "__main__":
    main()
