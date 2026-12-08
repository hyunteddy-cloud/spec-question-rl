"""Q-learning, Expected SARSA, DQN, REINFORCE.

에피소드가 길어야 4스텝이라 할인율은 1로 둔다.
표 기반(Q-learning, Expected SARSA)은 점수를 구간으로 나눈 상태를 쓰고,
DQN, REINFORCE는 점수 원값이 들어간 13차원 특징(env.Obs.features)을 쓴다.
"""
from __future__ import annotations

import numpy as np

from env import FEATURE_DIM, N_ACTIONS, ClarifyEnv, Obs, greedy_with_tiebreak
from nn import MLP, Adam


def linear_schedule(start: float, end: float, frac_done: float, decay_frac: float = 0.6) -> float:
    # 학습 앞 60% 동안 start -> end로 선형 감소, 이후 end 유지
    return end + (start - end) * max(0.0, 1.0 - frac_done / decay_frac)


class Tabular:
    """표 기반 TD 학습. 상태 = (점수 구간 3개, 질문 결과 3개)."""

    def __init__(self, kind: str, n_bins: int = 3, lr: float = 0.1, lr_decay: bool = True, eps_start: float = 1.0,
                 eps_end: float = 0.05, seed: int = 0):
        """lr_decay: 학습률 = max(lr, 1/방문 횟수). 0/1 보상이라 고정 lr이면 Q가 수렴 안 함."""
        assert kind in ("qlearning", "esarsa")
        self.kind, self.n_bins, self.lr, self.lr_decay = kind, n_bins, lr, lr_decay
        self.N: dict = {}  # (상태, 행동) 방문 횟수
        self.eps_start, self.eps_end = eps_start, eps_end
        self.rng = np.random.default_rng(seed)
        self.Q: dict = {}

    def _q(self, obs: Obs) -> np.ndarray:
        k = obs.key(self.n_bins)
        if k not in self.Q:
            self.Q[k] = np.zeros(N_ACTIONS)
        return self.Q[k]

    def greedy(self, obs: Obs) -> int:
        # 처음 보는 상태는 Q가 모두 0 -> 동점이면 제출 (모르면 묻지 않음)
        q = self.Q.get(obs.key(self.n_bins), np.zeros(N_ACTIONS))
        return greedy_with_tiebreak(q, obs.valid())

    def _act(self, obs: Obs, eps: float) -> int:
        # ε-greedy. 무작위 행동도 할 수 있는 행동(mask) 중에서만 고름
        v = obs.valid()
        if self.rng.random() < eps:
            return int(self.rng.choice(np.flatnonzero(v)))
        return self.greedy(obs)

    def _next_value(self, obs: Obs, eps: float) -> float:
        q, v = self._q(obs), obs.valid()
        if self.kind == "qlearning":
            # Q-learning: 다음 상태의 최댓값 (off-policy)
            return float(q[v].max())
        # Expected SARSA: 현재 ε-greedy 정책 아래 다음 상태 Q의 기댓값 (on-policy)
        probs = np.where(v, eps / v.sum(), 0.0)
        probs[self.greedy(obs)] += 1.0 - eps
        return float((probs * q).sum())

    def train_episode(self, env: ClarifyEnv, frac_done: float) -> None:
        eps = linear_schedule(self.eps_start, self.eps_end, frac_done)
        obs = env.reset()
        done = False
        while not done:
            a = self._act(obs, eps)
            nxt, r, done = env.step(a)
            target = r if done else r + self._next_value(nxt, eps)  # TD 목표 (γ = 1)
            q = self._q(obs)
            k = (obs.key(self.n_bins), a)
            self.N[k] = self.N.get(k, 0) + 1
            # 초반엔 1/N (표본 평균), 이후엔 lr로 바닥을 둠
            alpha = max(self.lr, 1.0 / self.N[k]) if self.lr_decay else self.lr
            q[a] += alpha * (target - q[a])
            obs = nxt


class DQN:
    """Q 함수를 MLP(13 -> 64 -> 64 -> 4)로 근사. 재현 버퍼 + 목표 신경망."""

    def __init__(self, lr: float = 1e-3, hidden: int = 64, batch: int = 64, buffer: int = 20000,
                 target_every: int = 250, warmup: int = 500, eps_start: float = 1.0, eps_end: float = 0.05,
                 seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.net = MLP([FEATURE_DIM, hidden, hidden, N_ACTIONS], self.rng)
        self.target = MLP([FEATURE_DIM, hidden, hidden, N_ACTIONS], self.rng)
        self.target.copy_from(self.net)  # 목표망: target_every 업데이트마다 복사
        self.opt = Adam(self.net.params(), lr)
        self.batch, self.target_every, self.warmup = batch, target_every, warmup
        self.eps_start, self.eps_end = eps_start, eps_end
        # 원형 재현 버퍼: (특징, 행동, 보상, 다음 특징, 다음 상태 mask, 종료 여부)
        n = buffer
        self.F = np.zeros((n, FEATURE_DIM))
        self.F2 = np.zeros((n, FEATURE_DIM))
        self.A = np.zeros(n, dtype=int)
        self.R = np.zeros(n)
        self.D = np.zeros(n)
        self.M2 = np.zeros((n, N_ACTIONS), dtype=bool)
        self.size, self.ptr, self.updates = 0, 0, 0

    def greedy(self, obs: Obs) -> int:
        q, _ = self.net.forward(obs.features()[None])
        return greedy_with_tiebreak(q[0], obs.valid())

    def _store(self, f, a, r, f2, m2, d) -> None:
        i = self.ptr
        self.F[i], self.A[i], self.R[i], self.F2[i], self.M2[i], self.D[i] = f, a, r, f2, m2, d
        self.ptr = (self.ptr + 1) % len(self.R)
        self.size = min(self.size + 1, len(self.R))

    def _update(self) -> None:
        idx = self.rng.integers(self.size, size=self.batch)
        q, acts = self.net.forward(self.F[idx])
        q2, _ = self.target.forward(self.F2[idx])
        # 목표 y = r + max_a' Q_target(s', a'). 할 수 없는 행동은 max에서 제외, 종료면 r만
        q2 = np.where(self.M2[idx], q2, -np.inf).max(axis=1)
        y = self.R[idx] + np.where(self.D[idx] > 0, 0.0, q2)
        rows = np.arange(self.batch)
        err = np.clip(q[rows, self.A[idx]] - y, -1.0, 1.0)  # Huber 손실의 기울기
        g = np.zeros_like(q)  # 고른 행동의 출력에만 기울기
        g[rows, self.A[idx]] = err / self.batch
        self.opt.step(self.net.backward(acts, g))
        self.updates += 1
        if self.updates % self.target_every == 0:
            self.target.copy_from(self.net)

    def train_episode(self, env: ClarifyEnv, frac_done: float) -> None:
        eps = linear_schedule(self.eps_start, self.eps_end, frac_done)
        obs = env.reset()
        done = False
        while not done:
            v = obs.valid()
            a = int(self.rng.choice(np.flatnonzero(v))) if self.rng.random() < eps else self.greedy(obs)
            nxt, r, done = env.step(a)
            self._store(obs.features(), a, r, nxt.features(), nxt.valid(), float(done))
            if self.size >= self.warmup:  # 버퍼가 어느 정도 찬 뒤부터 매 스텝 업데이트
                self._update()
            obs = nxt


class Reinforce:
    """정책 경사(REINFORCE). 정책 = softmax(MLP(13 -> 64 -> 4)), 기준선 = 배치 평균 리턴."""

    def __init__(self, lr: float = 3e-3, hidden: int = 64, batch_episodes: int = 16, entropy: float = 0.01,
                 seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.net = MLP([FEATURE_DIM, hidden, N_ACTIONS], self.rng)
        self.opt = Adam(self.net.params(), lr)
        self.batch_episodes, self.entropy = batch_episodes, entropy
        self.buf: list[list] = []

    def _probs(self, logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
        # 할 수 없는 행동은 확률 0이 되도록 마스크한 softmax
        z = np.where(mask, logits, -np.inf)
        z = z - z.max(axis=-1, keepdims=True)
        e = np.where(mask, np.exp(z), 0.0)
        return e / e.sum(axis=-1, keepdims=True)

    def greedy(self, obs: Obs) -> int:
        logits, _ = self.net.forward(obs.features()[None])
        return greedy_with_tiebreak(logits[0], obs.valid())

    def train_episode(self, env: ClarifyEnv, frac_done: float) -> None:
        obs = env.reset()
        steps, rewards, done = [], [], False
        while not done:
            f, m = obs.features(), obs.valid()
            logits, _ = self.net.forward(f[None])
            p = self._probs(logits[0], m)
            a = int(self.rng.choice(N_ACTIONS, p=p))
            obs, r, done = env.step(a)
            steps.append((f, m, a))
            rewards.append(r)
        returns = np.cumsum(rewards[::-1])[::-1]  # 할인율 1
        self.buf.append([(f, m, a, g) for (f, m, a), g in zip(steps, returns)])
        if len(self.buf) >= self.batch_episodes:  # 에피소드 batch_episodes개를 모아 한 번 업데이트
            self._update()

    def _update(self) -> None:
        rows = [s for ep in self.buf for s in ep]
        self.buf = []
        F = np.array([r[0] for r in rows])
        M = np.array([r[1] for r in rows])
        A = np.array([r[2] for r in rows])
        G = np.array([r[3] for r in rows])
        adv = G - G.mean()  # 배치 평균을 빼서 분산을 줄임
        logits, acts = self.net.forward(F)
        p = self._probs(logits, M)
        onehot = np.zeros_like(p)
        onehot[np.arange(len(A)), A] = 1.0
        logp = np.where(M, np.log(np.where(p > 0, p, 1.0)), 0.0)
        H = -(p * logp).sum(axis=1, keepdims=True)  # 엔트로피 (너무 빨리 한 행동으로 굳는 것 방지)
        # 손실 = −adv·log π(a) − β·H 의 로짓에 대한 기울기
        g = -adv[:, None] * (onehot - p) + self.entropy * p * (logp + H)
        g = np.where(M, g, 0.0) / len(A)
        self.opt.step(self.net.backward(acts, g))


def make_agent(algo: str, params: dict, seed: int):
    if algo in ("qlearning", "esarsa"):
        return Tabular(algo, seed=seed, **params)
    if algo == "dqn":
        return DQN(seed=seed, **params)
    if algo == "reinforce":
        return Reinforce(seed=seed, **params)
    raise ValueError(algo)
