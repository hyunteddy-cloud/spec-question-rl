"""질문/제출 환경.

상태: 의심 점수 (a, c, p), 종류별 질문 결과 (0 안 물음, 1 결함 없음, 2 해결), 질문 수
행동: 0-2 = a/c/p 질문, 3 = 제출
보상: 질문마다 -c, 제출 후 테스트 통과 시 +1
noise(ε): 결함이 있는 종류를 물었을 때 사용자가 확률 ε로 "문제없다"고 잘못 답한다.
          이때 상태는 1(결함 없음)로 기록되고 결함은 그대로 남는다. 에이전트는 실수인지 모른다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from data import TYPES, residual

SUBMIT = 3
N_ACTIONS = 4
FEATURE_DIM = 3 + 9 + 1  # 점수 3 + 질문 결과 one-hot 3x3 + 쓴 질문 비율


@dataclass(frozen=True)
class Obs:
    scores: tuple  # (a, c, p) 0~100
    status: tuple  # 종류별 0/1/2
    used: int
    budget: int

    def valid(self) -> np.ndarray:
        # 제출은 항상 가능. 질문은 한도 안에서, 아직 안 물은 종류만
        m = np.zeros(N_ACTIONS, dtype=bool)
        m[SUBMIT] = True
        if self.used < self.budget:
            for i in range(3):
                m[i] = self.status[i] == 0
        return m

    def bins(self, n_bins: int) -> tuple:
        # 0~100 점수를 n_bins개 구간으로 (3이면 0-33 / 33-67 / 67-100)
        return tuple(min(int(s / 100.0 * n_bins), n_bins - 1) for s in self.scores)

    def key(self, n_bins: int) -> tuple:
        """표 기반 방법의 상태: 점수 구간 + 질문 결과."""
        return self.bins(n_bins) + self.status

    def features(self) -> np.ndarray:
        """신경망 입력 (DQN, REINFORCE)."""
        f = np.zeros(FEATURE_DIM)
        f[:3] = np.asarray(self.scores) / 100.0
        for i, s in enumerate(self.status):
            f[3 + 3 * i + s] = 1.0
        f[12] = self.used / max(self.budget, 1)
        return f


def initial_obs(inst: dict, budget: int) -> Obs:
    return Obs(tuple(inst["scores"]), (0, 0, 0), 0, budget)


def ask(inst: dict, obs: Obs, a: int, failed: bool = False) -> Obs:
    """failed: 결함이 있는데 사용자가 잘못 답한 경우 (결함 없음으로 기록, 해결 안 됨)."""
    status = list(obs.status)
    status[a] = 2 if TYPES[a] in inst["defects"] and not failed else 1
    return Obs(obs.scores, tuple(status), obs.used + 1, obs.budget)


def pass_prob(inst: dict, obs: Obs) -> float:
    # 상태 2인 종류만 해결된 것으로 보고, 남은 결함 조합의 실측 통과율을 돌려줌
    resolved = {TYPES[i] for i, s in enumerate(obs.status) if s == 2}
    return inst["pass_by"][residual(inst["defects"], resolved)]


class ClarifyEnv:
    """학습용. 사례를 무작위로 뽑고, 제출하면 통과 여부를 베르누이로 뽑는다."""

    def __init__(self, instances: list[dict], c: float, budget: int = 3, seed: int = 0, noise: float = 0.0):
        self.instances, self.c, self.budget, self.noise = instances, c, budget, noise
        self.rng = np.random.default_rng(seed)
        self.inst = None
        self.obs = None

    def reset(self) -> Obs:
        self.inst = self.instances[self.rng.integers(len(self.instances))]
        self.obs = initial_obs(self.inst, self.budget)
        return self.obs

    def step(self, a: int):
        assert self.obs.valid()[a], "할 수 없는 행동"
        if a == SUBMIT:
            # 통과 여부는 실측 통과율로 베르누이 샘플링
            r = float(self.rng.random() < pass_prob(self.inst, self.obs))
            return self.obs, r, True
        # noise = 0이면 난수를 쓰지 않는다 (잡음 없는 기존 실험과 같은 난수 흐름 유지)
        failed = self.noise > 0 and TYPES[a] in self.inst["defects"] and self.rng.random() < self.noise
        self.obs = ask(self.inst, self.obs, a, failed)
        return self.obs, -self.c, False


def rollout(policy, inst: dict, c: float, budget: int, noise: float = 0.0):
    """결정적 정책 하나를 사례 하나에 적용한 기대값: (보상, 통과 확률, 질문 수, 해결 못 한 질문 수).

    사용자 답이 무작위(noise > 0)면 답의 갈래를 모두 따라가 확률로 가중 평균한다(최대 2^3 갈래).
    """

    def value(obs: Obs) -> np.ndarray:
        a = policy(obs)
        assert obs.valid()[a], f"정책이 할 수 없는 행동 {a} 을 골랐습니다"
        if a == SUBMIT:
            p = pass_prob(inst, obs)
            wasted = sum(1 for s in obs.status if s == 1)
            return np.array([p - c * obs.used, p, obs.used, wasted], dtype=float)
        if TYPES[a] in inst["defects"] and noise > 0:
            # 결함이 있는 종류: 확률 1-ε로 해결, ε로 실패 -> 두 갈래 가중 평균
            return (1 - noise) * value(ask(inst, obs, a)) + noise * value(ask(inst, obs, a, failed=True))
        return value(ask(inst, obs, a))

    return tuple(value(initial_obs(inst, budget)))


def evaluate(policy, instances: list[dict], c: float, budget: int, noise: float = 0.0) -> dict:
    """사례 전체에 대한 정확한 기대값(표본 잡음 없음)."""
    rows = np.array([rollout(policy, x, c, budget, noise) for x in instances])
    return {"return": rows[:, 0].mean(), "pass": rows[:, 1].mean(), "asks": rows[:, 2].mean(), "wasted": rows[:, 3].mean()}


def greedy_with_tiebreak(q: np.ndarray, valid: np.ndarray) -> int:
    """유효한 행동 중 값이 가장 큰 것. 같으면 제출을 고른다(모르는 상태에서는 묻지 않는다)."""
    q = np.where(valid, q, -np.inf)
    best = q.max()
    if valid[SUBMIT] and q[SUBMIT] >= best - 1e-12:
        return SUBMIT
    return int(np.flatnonzero(q >= best - 1e-12)[0])
