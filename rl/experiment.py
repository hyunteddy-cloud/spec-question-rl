"""실험 실행: c x seed x 알고리즘 x 하이퍼파라미터.

    python rl/experiment.py --instances runs/full/instances_qwen.json --out runs/rl/qwen
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policies as P  # noqa: E402
from agents import make_agent  # noqa: E402
from data import load, rank_normalize, split_by_task  # noqa: E402
from env import ClarifyEnv, Obs, evaluate  # noqa: E402

DEFAULTS = {
    "qlearning": {"lr": 0.002, "n_bins": 3},
    "esarsa": {"lr": 0.002, "n_bins": 3},
    "dqn": {"lr": 3e-4},
    "reinforce": {"lr": 3e-3},
}
HPARAM_GRID = {
    "qlearning": [
        {"lr": 0.002, "n_bins": 3}, {"lr": 0.02, "n_bins": 3}, {"lr": 0.1, "n_bins": 3, "lr_decay": False},
        {"lr": 0.002, "n_bins": 5}, {"lr": 0.002, "n_bins": 3, "eps_end": 0.2},
    ],
    "esarsa": [
        {"lr": 0.002, "n_bins": 3}, {"lr": 0.02, "n_bins": 3}, {"lr": 0.1, "n_bins": 3, "lr_decay": False},
        {"lr": 0.002, "n_bins": 5}, {"lr": 0.002, "n_bins": 3, "eps_end": 0.2},
    ],
    "dqn": [{"lr": 1e-4}, {"lr": 3e-4}, {"lr": 1e-3}, {"lr": 3e-4, "hidden": 32}, {"lr": 3e-4, "target_every": 1000}],
    "reinforce": [{"lr": 1e-3}, {"lr": 3e-3}, {"lr": 1e-2}, {"lr": 3e-3, "entropy": 0.0}, {"lr": 3e-3, "batch_episodes": 64}],
}

_G: dict = {}  # 작업 프로세스마다 한 번 읽어 둔 사례들


def config_name(params: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(params.items()))


def _init(main_path: str, transfer: dict, score_norm: str = "none") -> None:
    _G["main"] = load(main_path)
    _G["transfer"] = {name: load(p) for name, p in transfer.items()}
    _G["score_norm"] = score_norm


def _splits(seed: int):
    train, test = split_by_task(_G["main"], seed)
    train_tasks = {x["task_id"] for x in train}
    rank = _G.get("score_norm") == "rank"
    if rank:
        # 백분위는 각 LLM의 학습 문제 점수로만 만든다(평가 문제와 결함 정답은 보지 않음)
        train, test = rank_normalize(train, train), rank_normalize(train, test)
    transfer = {}
    for name, inst in _G["transfer"].items():
        t_train = [x for x in inst if x["task_id"] in train_tasks]
        t_test = [x for x in inst if x["task_id"] not in train_tasks]
        if rank and t_train:
            t_train, t_test = rank_normalize(t_train, t_train), rank_normalize(t_train, t_test)
        transfer[name] = (t_train, t_test)
    return train, test, transfer


def _rows(base: dict, policy, sets: dict, c: float, budget: int, noise: float = 0.0) -> list[dict]:
    out = []
    for split, inst in sets.items():
        if inst:
            out.append({**base, "split": split, **evaluate(policy, inst, c, budget, noise)})
    return out


def first_actions(policy, n_bins: int, budget: int) -> dict:
    """첫 행동을 점수 구간 조합마다 기록한다(구간 가운데 점수를 넣어 본다). 정책 해석 그림용."""
    out = {}
    for b in np.ndindex(n_bins, n_bins, n_bins):
        mid = tuple((bi + 0.5) * 100.0 / n_bins for bi in b)
        out["".join(map(str, b))] = int(policy(Obs(mid, (0, 0, 0), 0, budget)))
    return out


def run_baselines(job: dict) -> list[dict]:
    """규칙, DP, Oracle을 학습 문제로 만들고 학습/평가(/transfer) 문제에서 잰다."""
    c, seed, budget, n_bins, noise = job["c"], job["seed"], job["budget"], job["n_bins"], job["noise"]
    train, test, transfer = _splits(seed)
    voi, _ = P.fit_voi(train, c, budget, n_bins, noise=noise)
    dp, dp_info = P.fit_dp(train, c, budget, n_bins, fallback=voi, noise=noise)
    th, th_info = P.fit_threshold(train, c, budget, noise=noise)
    sets = {"train": train, "test": test, **{f"transfer:{k}": v[1] for k, v in transfer.items()}}
    rows = []
    for name, pol, info in (("never", P.never, {}), ("ask_all", P.ask_all, {}), ("threshold", th, th_info),
                            ("voi", voi, {}), ("dp_optimal", dp, dp_info)):
        base = {"kind": "baseline", "mode": job["mode"], "method": name, "config": json.dumps(info, default=float),
                "c": c, "seed": seed}
        rows += _rows(base, pol, sets, c, budget, noise)
    for split, inst in sets.items():
        if inst:
            rows.append({"kind": "baseline", "mode": job["mode"], "method": "oracle", "config": "{}", "c": c,
                         "seed": seed, "split": split, **P.oracle_return(inst, c, budget, noise)})
    # transfer 기준: 그 LLM 데이터로 다시 푼 DP
    for k, (t_train, t_test) in transfer.items():
        if t_train and t_test:
            v2, _ = P.fit_voi(t_train, c, budget, n_bins, noise=noise)
            dp2, _ = P.fit_dp(t_train, c, budget, n_bins, fallback=v2, noise=noise)
            base = {"kind": "baseline", "mode": job["mode"], "method": "dp_optimal_refit", "config": "{}", "c": c, "seed": seed}
            rows += _rows(base, dp2, {f"transfer:{k}": t_test}, c, budget, noise)
    if job.get("dump_policy"):
        rows.append({"kind": "policy", "method": "dp_optimal", "c": c, "seed": seed,
                     "first_actions": first_actions(dp, n_bins, budget)})
    return rows


def run_agent(job: dict) -> list[dict]:
    """에이전트 하나를 학습하고, eval_every마다 학습 곡선을, 끝에 최종 성능을 기록한다."""
    algo, params, c, seed, budget, noise = job["algo"], job["params"], job["c"], job["seed"], job["budget"], job["noise"]
    # seed가 바꾸는 것: 문제 분할, 신경망 초기값, 탐색, 환경 샘플링
    train, test, transfer = _splits(seed)
    agent = make_agent(algo, params, seed)
    env = ClarifyEnv(train, c, budget, seed=seed + 1000, noise=noise)
    n, every = job["episodes"], job["eval_every"]
    base = {"kind": "agent", "mode": job["mode"], "method": algo, "config": config_name(params), "c": c, "seed": seed}
    # 0 에피소드: 학습 전 정책 (Q 전부 0 -> 동점이면 제출, 신경망은 무작위 초기값)
    curve = [{"episode": 0, "train": evaluate(agent.greedy, train, c, budget, noise)["return"],
              "test": evaluate(agent.greedy, test, c, budget, noise)["return"]}]
    t0 = time.time()
    for e in range(n):
        agent.train_episode(env, e / n)
        if (e + 1) % every == 0 or e + 1 == n:
            curve.append({"episode": e + 1, "train": evaluate(agent.greedy, train, c, budget, noise)["return"],
                          "test": evaluate(agent.greedy, test, c, budget, noise)["return"]})
    sets = {"train": train, "test": test, **{f"transfer:{k}": v[1] for k, v in transfer.items()}}
    rows = _rows({**base, "episodes": n, "seconds": round(time.time() - t0, 1)}, agent.greedy, sets, c, budget, noise)
    rows.append({**base, "kind": "curve", "curve": curve})
    if job.get("dump_policy") and algo in ("qlearning", "esarsa"):
        rows.append({"kind": "policy", "method": algo, "c": c, "seed": seed,
                     "first_actions": first_actions(agent.greedy, params.get("n_bins", 3), budget)})
    if job.get("save_dir") and algo in ("dqn", "reinforce"):
        os.makedirs(job["save_dir"], exist_ok=True)
        path = os.path.join(job["save_dir"], f"{algo}_c{c}_seed{seed}.npz")
        np.savez(path, **{f"p{i}": p for i, p in enumerate(agent.net.params())}, meta=json.dumps(base))
    return rows


def run_job(job: dict) -> list[dict]:
    rows = run_baselines(job) if job["type"] == "baseline" else run_agent(job)
    for r in rows:
        r["noise"] = job["noise"]
        r["score_norm"] = job.get("score_norm", "none")
    return rows


def build_jobs(args) -> list[dict]:
    cs = [float(x) for x in args.c_values.split(",")]
    algos = args.algos.split(",")
    common = {"budget": args.budget, "episodes": args.episodes, "eval_every": args.eval_every, "noise": args.user_noise,
              "score_norm": args.score_norm}
    jobs = []
    for seed in range(args.seeds):
        if args.mode in ("c", "all"):
            for c in cs:
                main = abs(c - args.c_main) < 1e-12
                jobs.append({"type": "baseline", "mode": "c", "c": c, "seed": seed, "n_bins": args.n_bins,
                             "dump_policy": main and seed == 0, **common})
                for algo in algos:
                    jobs.append({"type": "agent", "mode": "c", "algo": algo, "params": DEFAULTS[algo], "c": c,
                                 "seed": seed, "dump_policy": main and seed == 0,
                                 "save_dir": os.path.join(args.out, "models") if main else None, **common})
        if args.mode in ("hparam", "all"):
            for algo in algos:
                for params in HPARAM_GRID[algo]:
                    if args.mode == "all" and params == DEFAULTS[algo]:
                        continue  # c 곡선 실험에서 이미 돌린 기본 설정
                    jobs.append({"type": "agent", "mode": "hparam", "algo": algo, "params": params,
                                 "c": args.c_main, "seed": seed, **common})
    # 오래 걸리는 DQN을 먼저 보내 마지막에 한 작업만 남는 일을 줄인다
    jobs.sort(key=lambda j: j.get("algo") != "dqn")
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True, help="rl/data.py 로 만든 사례 파일(주 실험용 LLM)")
    ap.add_argument("--transfer", action="append", default=[], metavar="이름=경로", help="다른 LLM의 사례 파일")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["c", "hparam", "all"], default="all")
    ap.add_argument("--algos", default="qlearning,esarsa,dqn,reinforce")
    ap.add_argument("--c-values", default="0.01,0.03,0.05,0.1,0.2")
    ap.add_argument("--c-main", type=float, default=0.05, help="하이퍼파라미터 비교와 정책 해석에 쓰는 c")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=200_000)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--budget", type=int, default=3, help="에피소드당 최대 질문 수")
    ap.add_argument("--user-noise", type=float, default=0.0,
                    help="결함이 있는 종류를 물었을 때 사용자가 '문제없다'고 잘못 답할 확률")
    ap.add_argument("--score-norm", choices=["none", "rank"], default="none",
                    help="rank: 의심 점수를 LLM마다 학습 문제 안의 백분위로 바꾼다(transfer용)")
    ap.add_argument("--n-bins", type=int, default=3, help="기준 정책(VOI, DP)의 점수 구간 수")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true", help="에피소드와 seed를 줄인 빠른 점검")
    args = ap.parse_args()
    if args.quick:
        args.episodes, args.eval_every, args.seeds = 4000, 1000, 2
    if args.c_main not in [float(x) for x in args.c_values.split(",")] and args.mode != "hparam":
        raise SystemExit("--c-main 은 --c-values 안에 있어야 합니다.")
    transfer = {}
    for t in args.transfer:
        name, _, path = t.partition("=")
        if not path:
            raise SystemExit("--transfer 는 이름=경로 형식입니다.")
        transfer[name] = path

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "results.jsonl")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} 가 이미 있습니다. 다른 --out 을 쓰거나 지우고 다시 실행하세요.")
    jobs = build_jobs(args)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "defaults": DEFAULTS, "hparam_grid": HPARAM_GRID, "n_jobs": len(jobs)}, f, indent=1)
    print(f"작업 {len(jobs)}개, 프로세스 {args.workers}개")
    t0 = time.time()
    done = 0
    with open(out_path, "w", encoding="utf-8") as f, Pool(args.workers, _init, (args.instances, transfer, args.score_norm)) as pool:
        for rows in pool.imap_unordered(run_job, jobs):
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")
            f.flush()
            done += 1
            if done % max(1, len(jobs) // 20) == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} 완료 ({time.time() - t0:.0f}초)", flush=True)
    print(f"결과: {out_path}")


if __name__ == "__main__":
    main()
