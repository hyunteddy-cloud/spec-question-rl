"""측정 결과 -> RL 사례 파일.

사례 = (문제, 명세). 측정 안 된 결함 조합의 통과율은 p(원본) * prod(r_t)로 채운다.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "measure"))
from common import DEFECT_TYPES, VARIANT_DEFECTS, parse_score, read_jsonl  # noqa: E402

TYPES = DEFECT_TYPES  # ["a", "c", "p"]
ALL_SUBSETS = ["".join(s) for k in range(4) for s in itertools.combinations(TYPES, k)]  # "", "a", ..., "acp"
DEFECTS_TO_VARIANT = {d: v for v, d in VARIANT_DEFECTS.items()}


def residual(defects: str, resolved: set) -> str:
    return "".join(t for t in TYPES if t in defects and t not in resolved)


def build_instances(tests: list[dict], dets: list[dict]) -> dict:
    # 문제별, 명세 종류별 통과율
    outcomes = defaultdict(lambda: defaultdict(list))
    for r in tests:
        outcomes[r["task_id"]][r["variant"]].append(1.0 if r["status"] == "passed" else 0.0)
    rate = {t: {v: float(np.mean(xs)) for v, xs in d.items()} for t, d in outcomes.items()}

    # r_t 전체 평균 (1t와 원본이 둘 다 있는 문제만)
    global_ratio = {}
    for t in TYPES:
        v1 = DEFECTS_TO_VARIANT[t]
        both = [d for d in rate.values() if "prompt" in d and v1 in d]
        num, den = sum(d[v1] for d in both), sum(d["prompt"] for d in both)
        global_ratio[t] = num / den if den > 0 else 1.0
    p0_global = float(np.mean([d["prompt"] for d in rate.values() if "prompt" in d])) if rate else 0.0

    scores = defaultdict(dict)
    missing_scores = 0
    for r in dets:
        s = parse_score(r.get("text") or "")
        scores[(r["task_id"], r["variant"])][r["defect"]] = s

    instances, n_filled = [], 0
    for task, d in sorted(rate.items()):
        p0 = d.get("prompt", p0_global)
        ratio = {}
        for t in TYPES:
            v1 = DEFECTS_TO_VARIANT[t]
            ratio[t] = d[v1] / p0 if (v1 in d and p0 > 0) else global_ratio[t]
        pass_by, filled = {}, []
        for sub in ALL_SUBSETS:
            v = DEFECTS_TO_VARIANT[sub]
            if v in d:
                pass_by[sub] = d[v]
            else:
                pass_by[sub] = float(np.clip(p0 * np.prod([ratio[t] for t in sub]), 0.0, 1.0))
                filled.append(sub)
        for v in d:  # 측정된 명세 하나하나가 사례가 된다
            sc = scores.get((task, v), {})
            vec = []
            for t in TYPES:
                if sc.get(t) is None:
                    missing_scores += 1
                    vec.append(50.0)
                else:
                    vec.append(float(sc[t]))
            instances.append({
                "task_id": task, "variant": v, "defects": VARIANT_DEFECTS[v],
                "scores": vec, "pass_by": pass_by, "filled": filled,
            })
            n_filled += len([s for s in filled if set(s) <= set(VARIANT_DEFECTS[v])])
    meta = {
        "n_instances": len(instances), "n_tasks": len(rate), "global_ratio": global_ratio,
        "missing_scores": missing_scores, "filled_reachable_cells": n_filled,
    }
    return {"meta": meta, "instances": instances}


def synthetic(n_tasks: int = 120, seed: int = 0, separation: float = 35.0) -> dict:
    """시험용 가짜 사례. 구조는 실제 측정과 같다(결함별 피해, 결함일수록 높은 의심 점수)."""
    rng = np.random.default_rng(seed)
    harm_mean = {"a": 0.25, "c": 0.45, "p": 0.6}
    instances = []
    for i in range(n_tasks):
        p0 = rng.beta(8, 2)
        harm = {t: rng.beta(2, 2 * (1 - m) / m) for t, m in harm_mean.items()}
        pass_by = {s: float(p0 * np.prod([1 - harm[t] for t in s])) for s in ALL_SUBSETS}
        for v, dfs in VARIANT_DEFECTS.items():
            if v != "prompt" and rng.random() < 0.25:
                continue  # 실제 데이터처럼 문제마다 있는 변형이 다르다
            vec = [float(np.clip(rng.normal(50 + (separation / 2 if t in dfs else -separation / 2), 18), 0, 100))
                   for t in TYPES]
            instances.append({"task_id": f"T/{i}", "variant": v, "defects": dfs, "scores": vec,
                              "pass_by": pass_by, "filled": []})
    return {"meta": {"synthetic": True, "n_instances": len(instances), "n_tasks": n_tasks}, "instances": instances}


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["instances"]


def rank_normalize(ref: list[dict], instances: list[dict]) -> list[dict]:
    """의심 점수를 ref 사례 안에서의 백분위(0~100)로 바꾼다. 결함 정답은 쓰지 않는다.

    LLM마다 점수 척도가 다르다(결함 없는 명세에 Claude는 60 안팎, Qwen은 26 안팎을 준다).
    순위로 바꾸면 척도는 맞춰지고 구분력(AUC)은 그대로다. 같은 점수는 가운데 순위를 준다.
    """
    cols = np.asarray([x["scores"] for x in ref], dtype=float)
    ranked = [np.sort(cols[:, j]) for j in range(cols.shape[1])]
    n = len(ref)
    out = []
    for x in instances:
        new = []
        for j, s in enumerate(x["scores"]):
            lo = np.searchsorted(ranked[j], s, "left")
            hi = np.searchsorted(ranked[j], s, "right")
            new.append(100.0 * (lo + hi) / (2 * n))
        out.append({**x, "scores": new})
    return out


def split_by_task(instances: list[dict], seed: int, train_frac: float = 0.7):
    """같은 문제의 변형이 학습과 평가에 섞이지 않도록 문제 단위로 나눈다."""
    tasks = sorted({x["task_id"] for x in instances})
    rng = np.random.default_rng(seed)
    rng.shuffle(tasks)
    cut = int(round(len(tasks) * train_frac))
    train_tasks = set(tasks[:cut])
    return [x for x in instances if x["task_id"] in train_tasks], [x for x in instances if x["task_id"] not in train_tasks]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", help="run_tests.py 결과")
    ap.add_argument("--detections", help="detect.py 결과")
    ap.add_argument("--synthetic", type=int, metavar="N_TASKS", help="측정 대신 가짜 사례를 만든다(시험용)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.synthetic:
        data = synthetic(args.synthetic)
    else:
        if not (args.tests and args.detections):
            raise SystemExit("--tests 와 --detections 를 함께 주세요(또는 --synthetic).")
        data = build_instances(read_jsonl(args.tests), read_jsonl(args.detections))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print(json.dumps(data["meta"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
