"""실험 결과 그림과 표.

--size slide (기본): PPT 한 장에 넣는 크기, 글자 최소 18pt. --size paper: 논문 한 쪽 폭, 최소 7pt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "measure"))
from common import VARIANTS, read_jsonl  # noqa: E402

# 방법별 색 (모든 그림에서 고정)
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RL = ["qlearning", "esarsa", "dqn", "reinforce"]
RULES = ["never", "ask_all", "threshold", "voi"]
COLOR = dict(zip(RL + RULES, SLOTS))
LABEL = {
    "qlearning": "Q-learning", "esarsa": "Expected SARSA", "dqn": "DQN", "reinforce": "REINFORCE",
    "never": "Never ask", "ask_all": "Ask all", "threshold": "Threshold rule", "voi": "VOI rule",
    "dp_optimal": "DP optimum", "oracle": "Oracle (knows defects)", "dp_optimal_refit": "DP optimum (refit)",
}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        15: 2.131, 20: 2.086, 30: 2.042}


def ci(xs) -> tuple[float, float]:
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 2:
        return float(xs.mean()), 0.0
    df = len(xs) - 1
    t = T975.get(df) or T975[min(T975, key=lambda k: abs(k - df))]
    return float(xs.mean()), float(t * xs.std(ddof=1) / np.sqrt(len(xs)))


# 글자 크기 3단계 (제목·축 이름 / 범례·주석 / 눈금)와 그림 크기
SIZES = {"slide": (22, 20, 18), "paper": (9, 8, 7)}
FIGSIZE = {
    # line: 오른쪽에 선 이름표, legend: 오른쪽 바깥에 범례 -> 저장 폭이 슬라이드 폭(13.33 in) 안에 들도록 본체를 줄임
    "slide": {"line": (12.0, 7.0), "legend": (9.0, 6.5), "grid": (13.0, 7.3), "bars": (10.0, 6.5)},
    "paper": {"line": (7.0, 4.2), "legend": (5.0, 3.9), "grid": (7.2, 4.6), "bars": (5.8, 3.6)},
}
S = {"base": 22, "mid": 20, "small": 18}
F = FIGSIZE["slide"]


def setup(size: str) -> None:
    global F
    base, mid, small = SIZES[size]
    S.update(base=base, mid=mid, small=small)
    F = FIGSIZE[size]
    plt.rcParams.update({
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base, "legend.fontsize": mid,
        "xtick.labelsize": small, "ytick.labelsize": small, "axes.titlelocation": "left",
        "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
        "lines.linewidth": 2.5 if size == "slide" else 1.6,
    })


def style(ax, xlabel: str, ylabel: str) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)


def title(ax, text: str, sub: str = "") -> None:
    ax.set_title(text + (f"\n{sub}" if sub else ""), loc="left", color=INK)


def k_format(x, _pos) -> str:
    return f"{x / 1000:g}k" if x >= 1000 else f"{x:g}"


def default_config(rows, method) -> str | None:
    """c 곡선 실험(mode=c)에 쓴 기본 설정 이름."""
    for r in rows:
        if r["kind"] == "agent" and r["mode"] == "c" and r["method"] == method:
            return r["config"]
    return None


def collect(rows, split: str, mode: str = "c"):
    """vals[(방법, c)][seed] = 기대 보상 등 지표. 에이전트는 mode가 맞는 것만."""
    vals = defaultdict(dict)
    for r in rows:
        if r.get("split") != split:
            continue
        if r["kind"] == "agent" and r["mode"] != mode:
            continue
        if r["kind"] in ("agent", "baseline"):
            vals[(r["method"], r["c"])][r["seed"]] = r
    return vals


def summary_table(rows, split: str, c: float, ref: str = "dp_optimal") -> list[dict]:
    vals = collect(rows, split)
    out = []
    methods = RL + RULES + ["dp_optimal", "dp_optimal_refit", "oracle"]
    for m in methods:
        d = vals.get((m, c))
        if not d:
            continue
        seeds = sorted(d)
        row = {"method": LABEL[m], "n_seeds": len(seeds)}
        for k in ("return", "pass", "asks", "wasted"):
            row[k] = ci([d[s][k] for s in seeds])
        refd = vals.get((ref, c), {})
        common = [s for s in seeds if s in refd]
        if common and m != ref:
            row["regret"] = ci([refd[s]["return"] - d[s]["return"] for s in common])
        out.append(row)
    return out


def fmt(mci) -> str:
    return f"{mci[0]:.4f} ± {mci[1]:.4f}"


def md_table(rows: list[dict], cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r[c]) if isinstance(r.get(c), tuple) else str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def learning_curves(rows, c: float):
    """방법별 seed 평균 학습 곡선: {방법: (에피소드, 평균, 신뢰구간 반폭)}."""
    curves = defaultdict(list)
    for r in rows:
        if r["kind"] == "curve" and r["mode"] == "c" and abs(r["c"] - c) < 1e-12:
            curves[r["method"]].append(r["curve"])
    out = {}
    for m, cvs in curves.items():
        eps = [p["episode"] for p in cvs[0]]
        Y = np.array([[p["test"] for p in cv] for cv in cvs])
        stats = [ci(Y[:, j]) for j in range(Y.shape[1])]
        out[m] = (np.array(eps), np.array([s[0] for s in stats]), np.array([s[1] for s in stats]))
    return out


def fig_curves(rows, c: float, out: str) -> None:
    lc = learning_curves(rows, c)
    if not lc:
        return
    fig, ax = plt.subplots(figsize=F["line"])
    base = collect(rows, "test")
    for m in RL:
        if m not in lc:
            continue
        eps, mu, hw = lc[m]
        ax.plot(eps, mu, color=COLOR[m], label=LABEL[m])
        ax.fill_between(eps, mu - hw, mu + hw, color=COLOR[m], alpha=0.15, linewidth=0)
    refs = []
    for ref, color, ls in (("dp_optimal", INK, "-"), ("oracle", INK2, ":")):
        d = base.get((ref, c))
        if d:
            refs.append((np.mean([v["return"] for v in d.values()]), color, ls, LABEL[ref]))
    rule_means = {m: np.mean([v["return"] for v in base[(m, c)].values()]) for m in RULES if (m, c) in base}
    if rule_means:
        best = max(rule_means, key=rule_means.get)
        refs.append((rule_means[best], INK2, "--", f"Best rule: {LABEL[best]}"))
    for y, color, ls, lab in refs:
        ax.axhline(y, color=color, linestyle=ls, linewidth=1.5, label=lab)
    ax.xaxis.set_major_formatter(FuncFormatter(k_format))
    ax.margins(x=0.02)
    # RL 선들이 가까이 몰려 선 끝 이름표는 자기 선에서 멀어지므로, 범례 하나로 모두 표시
    style(ax, "Training episodes", "Expected return (test tasks)")
    title(ax, f"Learning curves, question cost c = {c}", "mean ± 95% CI over seeds")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    fig.savefig(os.path.join(out, "fig_learning_curves.png"))
    plt.close(fig)


def fig_c_sweep(rows, out: str) -> None:
    vals = collect(rows, "test")
    cs = sorted({c for (_, c) in vals})
    if len(cs) < 2:
        return
    for metric, ylabel, fname, ttl in (
        ("regret", "Regret vs DP optimum", "fig_c_regret.png", "Regret by question cost (lower is better)"),
        ("asks", "Questions per episode", "fig_c_asks.png", "Questions asked by question cost"),
    ):
        fig, ax = plt.subplots(figsize=F["legend"])
        for m in RL + RULES:
            xs, mu, hw = [], [], []
            for c in cs:
                d, ref = vals.get((m, c)), vals.get(("dp_optimal", c), {})
                if not d:
                    continue
                if metric == "regret":
                    s = ci([ref[k]["return"] - d[k]["return"] for k in d if k in ref])
                else:
                    s = ci([v["asks"] for v in d.values()])
                xs.append(c)
                mu.append(s[0])
                hw.append(s[1])
            if xs:
                ax.errorbar(xs, mu, yerr=hw, color=COLOR[m], linestyle="-" if m in RL else "--", marker="o",
                            markersize=7, capsize=4, label=LABEL[m])
        if metric == "regret":
            ax.axhline(0, color=INK, linewidth=1)
        else:
            for ref, color, ls in (("dp_optimal", INK, "-"), ("oracle", INK2, ":")):
                pts = [(c, np.mean([v["asks"] for v in vals[(ref, c)].values()])) for c in cs if (ref, c) in vals]
                if pts:
                    ax.plot(*zip(*pts), color=color, linestyle=ls, label=LABEL[ref])
        ax.set_xscale("log")
        ax.set_xticks(cs)
        ax.set_xticklabels([f"{c:g}" for c in cs])
        ax.minorticks_off()
        style(ax, "Question cost c (log scale)", ylabel)
        title(ax, ttl, "test tasks, mean ± 95% CI over seeds; solid = RL, dashed = fixed rules")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.savefig(os.path.join(out, fname))
        plt.close(fig)


def hparam_rows(rows, c: float):
    d = defaultdict(dict)
    for r in rows:
        if r["kind"] == "agent" and r.get("split") == "test" and abs(r["c"] - c) < 1e-12:
            if r["mode"] == "hparam" or r["config"] == default_config(rows, r["method"]):
                d[(r["method"], r["config"])][r["seed"]] = r
    train = defaultdict(dict)
    for r in rows:
        if r["kind"] == "agent" and r.get("split") == "train" and abs(r["c"] - c) < 1e-12:
            train[(r["method"], r["config"])][r["seed"]] = r["return"]
    return d, train


PARAM_NAMES = {"lr": "lr", "n_bins": "bins", "lr_decay": "lr decay", "eps_end": "final ε", "hidden": "hidden",
               "target_every": "target every", "entropy": "entropy", "batch_episodes": "batch"}


def parse_config(cfg: str) -> dict:
    return dict(kv.split("=", 1) for kv in cfg.split(",") if "=" in kv)


def config_label(cfg: str, default: str | None) -> str:
    """기본 설정과 다른 값만 짧게 표시."""
    if cfg == default or default is None:
        return "default"
    a, b = parse_config(cfg), parse_config(default)
    if a.get("lr_decay") == "False":
        a.pop("lr_decay")
        a["lr"] = "fixed " + a["lr"]
    if a.get("entropy") in ("0.0", "0"):
        a.pop("entropy")
        a["entropy"] = "off"
    diff = [f"{PARAM_NAMES.get(k, k)} {v}" for k, v in a.items() if b.get(k) != v]
    diff += [f"{PARAM_NAMES.get(k, k)} off" for k in b if k not in a]
    return ", ".join(diff) or "default"


def fig_hparam(rows, c: float, out: str):
    d, train = hparam_rows(rows, c)
    if not d:
        return []
    dp = collect(rows, "test").get(("dp_optimal", c), {})
    dp_mean = np.mean([v["return"] for v in dp.values()]) if dp else None
    algos = [m for m in RL if any(k[0] == m for k in d)]
    ncol = 2 if len(algos) > 1 else 1
    nrow = int(np.ceil(len(algos) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=F["grid"], squeeze=False)
    table = []
    for ax, m in zip(axes.flat, algos):
        default = default_config(rows, m)
        cfgs = sorted((k[1] for k in d if k[0] == m), key=lambda k: (k != default, k))
        ys = np.arange(len(cfgs))[::-1]
        stats = [ci([v["return"] for v in d[(m, k)].values()]) for k in cfgs]
        # 차이가 작아 축을 0에서 시작하지 않으므로 막대 대신 점 + 신뢰구간
        ax.errorbar([s[0] for s in stats], ys, xerr=[s[1] for s in stats], fmt="o", color=COLOR[m],
                    markersize=10, capsize=5, elinewidth=2)
        ax.set_yticks(ys)
        ax.set_yticklabels([config_label(k, default) for k in cfgs])
        if dp_mean is not None:
            ax.axvline(dp_mean, color=INK, linewidth=1.5)
        lo = min(s[0] - s[1] for s in stats)
        hi = max([s[0] + s[1] for s in stats] + ([dp_mean] if dp_mean is not None else []))
        pad = (hi - lo) * 0.1 + 1e-3
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-0.6, len(cfgs) - 0.4)
        style(ax, "", "")
        ax.set_title(LABEL[m], loc="left", color=INK)
        for k, s in zip(cfgs, stats):
            tr = ci(list(train[(m, k)].values())) if train.get((m, k)) else (float("nan"), 0)
            table.append({"algorithm": LABEL[m], "config": k + (" (default)" if k == default else ""),
                          "n_seeds": len(d[(m, k)]), "test_return": s, "train_return": tr})
    for ax in axes.flat[len(algos):]:
        ax.set_visible(False)
    fig.suptitle(f"Hyperparameters (c = {c}): expected return on test tasks\nmean ± 95% CI over seeds; black line = DP optimum",
                 x=0.01, ha="left", color=INK, fontsize=S["base"])
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_hparam.png"))
    plt.close(fig)
    return table


ACTION_LABEL = {0: "ask a", 1: "ask c", 2: "ask p", 3: "submit"}
# 행동은 칸 안 글자로 구분, 색은 질문/제출만
ACTION_COLOR = {0: "#4d4d4d", 1: "#4d4d4d", 2: "#4d4d4d", 3: "#ececec"}


def fig_policy(rows, out: str) -> None:
    pols = [r for r in rows if r["kind"] == "policy"]
    if not pols:
        return
    order = [m for m in ("dp_optimal", "qlearning") if any(p["method"] == m for p in pols)]
    n_bins = round(len(pols[0]["first_actions"]) ** (1 / 3))
    names = ["low", "mid", "high"] if n_bins == 3 else [str(b) for b in range(n_bins)]
    fig, axes = plt.subplots(len(order), n_bins, figsize=F["grid"], squeeze=False)
    for i, m in enumerate(order):
        fa = next(p for p in pols if p["method"] == m)["first_actions"]
        for bp in range(n_bins):
            ax = axes[i, bp]
            for ba in range(n_bins):
                for bc in range(n_bins):
                    a = fa[f"{ba}{bc}{bp}"]
                    ax.add_patch(plt.Rectangle((bc, ba), 0.94, 0.94, color=ACTION_COLOR[a]))
                    ax.text(bc + 0.47, ba + 0.47, ACTION_LABEL[a], ha="center", va="center", fontsize=S["small"],
                            color="#ffffff" if a != 3 else INK)
            ax.set_xlim(-0.03, n_bins)
            ax.set_ylim(-0.03, n_bins)
            ax.set_xticks(np.arange(n_bins) + 0.47)
            ax.set_yticks(np.arange(n_bins) + 0.47)
            ax.set_xticklabels(names if i == len(order) - 1 else [], color=INK2)
            ax.set_yticklabels(names if bp == 0 else [], color=INK2)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{LABEL[m]}, p score {names[bp]}", loc="left", fontsize=S["mid"], color=INK)
            if i == len(order) - 1:
                ax.set_xlabel("c score", color=INK2)
            if bp == 0:
                ax.set_ylabel("a score", color=INK2)
    c = pols[0]["c"]
    fig.suptitle(f"First action by suspicion-score bin (c = {c})", x=0.01, ha="left", color=INK, fontsize=S["base"])
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_policy_first_action.png"))
    plt.close(fig)


def fig_measurement(tests: dict, out: str):
    """LLM별, 명세 종류별 통과율 (문제 단위 부트스트랩 95% CI)."""
    rng = np.random.default_rng(0)
    stats, table = {}, []
    for name, path in tests.items():
        per = defaultdict(lambda: defaultdict(list))
        for r in read_jsonl(path):
            per[r["variant"]][r["task_id"]].append(r["status"] == "passed")
        for v in VARIANTS:
            if v not in per:
                continue
            x = np.array([np.mean(s) for s in per[v].values()])
            boots = [rng.choice(x, len(x)).mean() for _ in range(2000)]
            stats[(name, v)] = (x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(x))
            table.append({"llm": name, "variant": v, "n_tasks": len(x), "pass_rate": round(float(x.mean()), 4),
                          "ci_low": round(float(stats[(name, v)][1]), 4), "ci_high": round(float(stats[(name, v)][2]), 4)})
    if not stats:
        return []
    variants = [v for v in VARIANTS if any((n, v) in stats for n in tests)]
    names = list(tests)
    fig, ax = plt.subplots(figsize=F["bars"])
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        xs = [j + (i - (len(names) - 1) / 2) * w for j, v in enumerate(variants) if (n, v) in stats]
        s = [stats[(n, v)] for v in variants if (n, v) in stats]
        ax.bar(xs, [t[0] for t in s], width=w * 0.9, color=SLOTS[i], label=n,
               yerr=[[t[0] - t[1] for t in s], [t[2] - t[0] for t in s]],
               error_kw={"ecolor": INK2, "capsize": 3, "linewidth": 1})
    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(["original" if v == "prompt" else v.replace("prompt", "") for v in variants])
    ax.set_ylim(0, 1)
    style(ax, "Specification (a ambiguity, c inconsistency, p incompleteness)", "Test pass rate")
    title(ax, "Pass rate without asking, by defect", "mean over tasks, bootstrap 95% CI")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(os.path.join(out, "fig_measurement_pass_rate.png"))
    plt.close(fig)
    return table


def convergence_table(rows, tol: float = 0.01) -> list[dict]:
    """방법·c별: 평가 문제 기대 보상(seed 평균)이 DP(평가) - tol 안에 처음 들어온 에피소드."""
    base = collect(rows, "test")
    cs = sorted({r["c"] for r in rows if r["kind"] == "curve" and r["mode"] == "c"})
    out = []
    for c in cs:
        d = base.get(("dp_optimal", c))
        if not d:
            continue
        target = np.mean([v["return"] for v in d.values()])
        lc = learning_curves(rows, c)
        for m in RL:
            if m not in lc:
                continue
            eps, mu, _ = lc[m]
            hit = next((int(e) for e, v in zip(eps, mu) if v >= target - tol), None)
            out.append({"method": LABEL[m], "c": c, "dp_test": round(float(target), 4),
                        "start": round(float(mu[0]), 4) if eps[0] == 0 else "",
                        "episodes_to_dp_minus_tol": hit if hit is not None else "not reached",
                        "final": round(float(mu[-1]), 4), "checkpoint_every": int(eps[1] - eps[0]) if len(eps) > 1 else ""})
    return out


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            vals = []
            for c in cols:
                v = r.get(c, "")
                vals.append(f"{v[0]:.6f}±{v[1]:.6f}" if isinstance(v, tuple) else str(v).replace(",", ";"))
            f.write(",".join(vals) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", action="append", default=[],
                    help="experiment.py 의 results.jsonl. 여러 번 주면 합쳐서 그린다 "
                         "(예: 본 실험 결과 + 같은 LLM의 --mode hparam 결과). 설정은 첫 파일 옆의 config.json 을 따른다")
    ap.add_argument("--tests", action="append", default=[], metavar="이름=경로", help="측정 채점 결과(통과율 그림용)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", choices=sorted(SIZES), default="slide", help="slide: PPT용(기본), paper: 논문 폭")
    args = ap.parse_args()
    setup(args.size)
    os.makedirs(args.out, exist_ok=True)
    md = []

    if args.tests:
        tests = dict(t.split("=", 1) for t in args.tests)
        mt = fig_measurement(tests, args.out)
        write_csv(os.path.join(args.out, "table_measurement.csv"), mt)

    if args.results:
        rows = [r for path in args.results for r in read_jsonl(path)]
        cfg_path = os.path.join(os.path.dirname(args.results[0]), "config.json")
        c_main = json.load(open(cfg_path, encoding="utf-8"))["c_main"] if os.path.exists(cfg_path) else 0.05
        cols = ["method", "n_seeds", "return", "pass", "asks", "wasted", "regret"]
        main_t = summary_table(rows, "test", c_main)
        md += [f"## 주 결과 (평가 문제, c = {c_main})", "", md_table(main_t, cols), ""]
        write_csv(os.path.join(args.out, "table_main.csv"), main_t)
        train_t = summary_table(rows, "train", c_main)
        md += [f"## 학습 문제에서의 결과 (c = {c_main})", "", md_table(train_t, cols), ""]

        cs = sorted({r["c"] for r in rows if r.get("kind") == "baseline"})
        for c in cs:
            if c != c_main:
                md += [f"## 평가 문제, c = {c}", "", md_table(summary_table(rows, "test", c), cols), ""]

        splits = sorted({r["split"] for r in rows if str(r.get("split", "")).startswith("transfer:")})
        for sp in splits:
            t = summary_table(rows, sp, c_main, ref="dp_optimal_refit")
            md += [f"## 다른 LLM으로 옮겨 평가: {sp.split(':', 1)[1]} (c = {c_main}, regret 기준 = 그 LLM에서 다시 푼 DP)",
                   "", md_table(t, cols), ""]
            write_csv(os.path.join(args.out, f"table_{sp.replace(':', '_')}.csv"), t)

        ht = fig_hparam(rows, c_main, args.out)
        if ht:
            md += [f"## 하이퍼파라미터 비교 (c = {c_main})", "",
                   md_table(ht, ["algorithm", "config", "n_seeds", "test_return", "train_return"]), ""]
            write_csv(os.path.join(args.out, "table_hparam.csv"), ht)
        conv = convergence_table(rows)
        if conv:
            md += ["## 수렴 속도 (평가 문제 기대 보상이 DP - 0.01 안에 처음 들어온 에피소드, seed 평균 곡선)", "",
                   md_table(conv, list(conv[0])), ""]
            write_csv(os.path.join(args.out, "table_convergence.csv"), conv)
        fig_curves(rows, c_main, args.out)
        fig_c_sweep(rows, args.out)
        fig_policy(rows, args.out)

    with open(os.path.join(args.out, "tables.md"), "w", encoding="utf-8") as f:
        f.write("# 결과 표 (평균 ± 95% 신뢰구간, seed 단위)\n\n" + "\n".join(md))
    print("만든 파일:", ", ".join(sorted(os.listdir(args.out))))


if __name__ == "__main__":
    main()
