"""저장된 DQN / REINFORCE 가중치(.npz)를 불러와 평가한다.

    python rl/eval_model.py --model runs/rl/qwen/models/reinforce_c0.05_seed0.npz \
        --instances runs/full/instances_qwen.json

가중치와 함께 저장된 정보(방법, c, seed)로 학습 때와 같은 문제 분할을 다시 만들고,
평가 문제에서 기대 보상, 통과 확률, 질문 수를 계산한다.
같은 실행의 results.jsonl 이 옆에 있으면 거기 기록된 값과 같은지도 확인한다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load, rank_normalize, split_by_task  # noqa: E402
from env import Obs, evaluate, greedy_with_tiebreak  # noqa: E402
from nn import MLP  # noqa: E402


def load_policy(path: str):
    """(정책 함수, 저장 정보). 정책은 신경망 출력이 가장 큰 행동을 고른다 (DQN은 Q값, REINFORCE는 로짓)."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    arrays = [z[f"p{i}"] for i in range(len(z.files) - 1)]
    n = len(arrays) // 2  # 앞 절반이 가중치, 뒤 절반이 편향 (nn.MLP.params 순서)
    sizes = [arrays[0].shape[0]] + [w.shape[1] for w in arrays[:n]]
    net = MLP(sizes, np.random.default_rng(0))
    for p, saved in zip(net.params(), arrays):
        p[...] = saved

    def policy(obs: Obs) -> int:
        out, _ = net.forward(obs.features()[None])
        return greedy_with_tiebreak(out[0], obs.valid())

    return policy, meta, sizes


def recorded(model_path: str, meta: dict, split: str):
    """같은 실행의 results.jsonl 에서 이 모델의 평가 기록을 찾는다. 없으면 None."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(model_path))), "results.jsonl")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if (r.get("kind") == "agent" and r.get("mode") == "c" and r.get("split") == split
                    and r["method"] == meta["method"] and r["seed"] == meta["seed"] and abs(r["c"] - meta["c"]) < 1e-12):
                return r
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="experiment.py 가 저장한 .npz")
    ap.add_argument("--instances", required=True, help="학습에 쓴 LLM의 사례 파일 (다른 LLM 것을 주면 그 LLM에서의 성능)")
    ap.add_argument("--budget", type=int, default=3)
    ap.add_argument("--user-noise", type=float, default=0.0, help="사용자 오류율 실험의 모델이면 학습 때와 같은 값")
    ap.add_argument("--score-norm", choices=["none", "rank"], default="none", help="백분위 점수로 학습한 모델이면 rank")
    args = ap.parse_args()

    policy, meta, sizes = load_policy(args.model)
    c, seed = meta["c"], meta["seed"]
    train, test = split_by_task(load(args.instances), seed)
    if args.score_norm == "rank":
        train, test = rank_normalize(train, train), rank_normalize(train, test)
    print(f"{meta['method']} ({meta['config']}), c = {c}, seed = {seed}, 신경망 {'-'.join(map(str, sizes))}")
    for name, inst in (("학습 문제", train), ("평가 문제", test)):
        r = evaluate(policy, inst, c, args.budget, args.user_noise)
        print(f"  {name} {len(inst):4d}건: 기대 보상 {r['return']:.4f}, 통과 확률 {r['pass']:.4f}, "
              f"질문 수 {r['asks']:.2f} (그중 결함 없는 종류 {r['wasted']:.2f})")
    rec = recorded(args.model, meta, "test")
    if rec is not None:
        same = abs(rec["return"] - r["return"]) < 1e-9
        print(f"  results.jsonl 의 평가 기록 {rec['return']:.4f} 과 " + ("일치" if same else "다름 (사례 파일이나 옵션이 학습 때와 다른지 확인)"))


if __name__ == "__main__":
    main()
