"""비교용 정책: never, ask_all, threshold, voi, DP 최적해, oracle."""
from __future__ import annotations

import itertools
from collections import defaultdict
from functools import lru_cache

import numpy as np

from data import TYPES, residual
from env import SUBMIT, Obs, evaluate


def never(obs: Obs) -> int:
    return SUBMIT


def ask_all(obs: Obs) -> int:
    v = obs.valid()
    for i in range(3):
        if v[i]:
            return i
    return SUBMIT


def make_threshold(tau: float):
    def policy(obs: Obs) -> int:
        v = obs.valid()
        for i in range(3):
            if v[i] and obs.scores[i] >= tau:
                return i
        return SUBMIT

    return policy


def fit_threshold(train: list[dict], c: float, budget: int, grid=range(0, 101, 5), noise: float = 0.0):
    best = max(grid, key=lambda tau: evaluate(make_threshold(tau), train, c, budget, noise)["return"])
    return make_threshold(best), {"tau": best}


def fit_voi(train: list[dict], c: float, budget: int, n_bins: int, noise: float = 0.0):
    """종류별 P(결함 | 점수 구간)와 해결 시 평균 이득을 학습 데이터에서 추정. 질문 가치 = P * (1 - noise) * 이득."""
    present = defaultdict(lambda: [0, 0])  # (t, 구간) -> [결함 있음, 전체]
    gains = {t: [] for t in TYPES}
    for x in train:
        for i, t in enumerate(TYPES):
            b = min(int(x["scores"][i] / 100.0 * n_bins), n_bins - 1)
            present[(i, b)][1] += 1
            if t in x["defects"]:
                present[(i, b)][0] += 1
                d = x["defects"]
                gains[t].append(x["pass_by"][residual(d, {t})] - x["pass_by"][d])
    gain = {i: (float(np.mean(gains[t])) if gains[t] else 0.0) for i, t in enumerate(TYPES)}
    prior = {i: np.mean([t in x["defects"] for x in train]) for i, t in enumerate(TYPES)}

    def policy(obs: Obs) -> int:
        v, bins = obs.valid(), obs.bins(n_bins)
        best, best_val = SUBMIT, c
        for i in range(3):
            if not v[i]:
                continue
            k, n = present.get((i, bins[i]), (0, 0))
            p = k / n if n else prior[i]
            v_ask = p * (1 - noise) * gain[i]
            if v_ask > best_val:
                best, best_val = i, v_ask
        return best

    return policy, {"gain": gain}


def fit_dp(train: list[dict], c: float, budget: int, n_bins: int, fallback=None, noise: float = 0.0):
    """상태 (점수 구간, 질문 결과)에서 학습 데이터 기준 정확한 최적 정책 (DP).

    같은 상태의 학습 사례들을 그 상태에 이를 확률로 가중한다. 물은 종류마다
      답 2(해결): [결함 있음] * (1 - noise)
      답 1(없음): [결함 없음] + [결함 있음] * noise   (사용자 실수일 수 있음)
    noise = 0이면 가중치가 0/1이 되어, 상태와 맞는 사례만 고르는 것과 같다.
    """
    groups = defaultdict(list)
    for x in train:
        b = tuple(min(int(s / 100.0 * n_bins), n_bins - 1) for s in x["scores"])
        groups[b].append(x)

    def weights(xs, status) -> np.ndarray:
        w = np.ones(len(xs))
        for i, s in enumerate(status):
            if s == 0:
                continue
            has = np.array([TYPES[i] in x["defects"] for x in xs], dtype=float)
            w *= has * (1 - noise) if s == 2 else (1 - has) + has * noise
        return w

    @lru_cache(maxsize=None)
    def value(bins: tuple, status: tuple):
        xs = groups[bins]
        w = weights(xs, status)
        W = w.sum()
        resolved = {TYPES[i] for i, s in enumerate(status) if s == 2}
        q = np.full(4, -np.inf)
        # 제출: 이 상태에 있을 수 있는 사례들의 가중 평균 통과율
        q[SUBMIT] = float(np.dot(w, [x["pass_by"][residual(x["defects"], resolved)] for x in xs]) / W)
        used = sum(1 for s in status if s != 0)
        if used < budget:
            for i in range(3):
                if status[i] != 0:
                    continue
                has = np.array([TYPES[i] in x["defects"] for x in xs], dtype=float)
                p2 = float(np.dot(w, has) * (1 - noise) / W)  # 답이 '해결'일 확률
                total = 0.0
                for outcome, prob in ((2, p2), (1, 1 - p2)):
                    if prob <= 1e-12:
                        continue
                    nxt = list(status)
                    nxt[i] = outcome
                    total += prob * value(bins, tuple(nxt))[0]
                q[i] = -c + total  # 질문: 비용 + 답(해결/없음)별 다음 상태 가치의 기댓값
        # 동점(부동소수점 오차 이내)이면 제출, 아니면 번호가 가장 작은 질문
        best = SUBMIT if q[SUBMIT] >= q.max() - 1e-9 else int(np.flatnonzero(q >= q.max() - 1e-9)[0])
        return float(q[best]), best

    fb = fallback or never  # 학습 데이터에 없던 점수 구간 조합은 fallback 정책 사용

    def policy(obs: Obs) -> int:
        b = obs.bins(n_bins)
        if b not in groups or weights(groups[b], obs.status).sum() <= 0:
            return fb(obs)
        return value(b, obs.status)[1]

    coverage = len(groups)
    return policy, {"train_states": coverage, "n_bins": n_bins}


def oracle_return(instances: list[dict], c: float, budget: int, noise: float = 0.0) -> dict:
    """실제 결함을 아는 경우: 결함 중 어떤 것을 물을지만 최적으로 고른다. 기대 보상의 상한.

    질문 하나는 확률 1 - noise로 성공한다. 물은 집합 S에서 성공한 부분집합 R마다 확률을 곱해 평균.
    """
    rows = []
    for x in instances:
        d = x["defects"]
        best = None
        for k in range(min(len(d), budget) + 1):
            for s in itertools.combinations(d, k):
                p = 0.0
                for j in range(k + 1):
                    for r in itertools.combinations(s, j):
                        p += (1 - noise) ** j * noise ** (k - j) * x["pass_by"][residual(d, set(r))]
                val = (p - c * k, p, k, noise * k)
                if best is None or val[0] > best[0] + 1e-12:
                    best = val
        rows.append(best)
    rows = np.array(rows)
    return {"return": rows[:, 0].mean(), "pass": rows[:, 1].mean(), "asks": rows[:, 2].mean(), "wasted": rows[:, 3].mean()}
