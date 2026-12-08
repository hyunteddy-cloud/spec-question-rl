"""numpy MLP + Adam (DQN, REINFORCE용)."""
from __future__ import annotations

import numpy as np


class MLP:
    """완전연결 + ReLU. 마지막 층은 활성화 없음."""

    def __init__(self, sizes: list[int], rng: np.random.Generator):
        self.W, self.b = [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):  # He 초기화
            self.W.append(rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out)))
            self.b.append(np.zeros(n_out))

    def params(self) -> list[np.ndarray]:
        return self.W + self.b

    def copy_from(self, other: "MLP") -> None:
        for p, q in zip(self.params(), other.params()):
            p[...] = q

    def forward(self, x: np.ndarray):
        """출력과, 역전파에 필요한 중간값."""
        acts = [x]
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
            acts.append(h)
        return h, acts

    def backward(self, acts: list[np.ndarray], grad_out: np.ndarray) -> list[np.ndarray]:
        """grad_out = dL/d출력. [dL/dW..., dL/db...] 반환."""
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        g = grad_out
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ g
            gb[i] = g.sum(axis=0)
            if i > 0:
                g = (g @ self.W[i].T) * (acts[i] > 0)  # ReLU 미분: 활성화가 양수인 곳만 통과
        return gW + gb


class Adam:
    """Adam + 전체 기울기 노름 clip (초반 큰 기울기로 발산하는 것 방지)."""

    def __init__(self, params: list[np.ndarray], lr: float, betas=(0.9, 0.999), eps=1e-8, clip: float = 10.0):
        self.params, self.lr, self.b1, self.b2, self.eps, self.clip = params, lr, betas[0], betas[1], eps, clip
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray]) -> None:
        norm = np.sqrt(sum(float((g * g).sum()) for g in grads))
        scale = min(1.0, self.clip / (norm + 1e-12))
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            g = g * scale
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            mh = m / (1 - self.b1**self.t)  # 편향 보정
            vh = v / (1 - self.b2**self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)
