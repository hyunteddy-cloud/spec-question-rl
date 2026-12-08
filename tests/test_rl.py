"""RL 코드 테스트 (가짜 데이터)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "rl"))
import policies as P  # noqa: E402
from agents import Reinforce, make_agent  # noqa: E402
from data import ALL_SUBSETS, build_instances, rank_normalize, split_by_task, synthetic  # noqa: E402
from env import SUBMIT, ClarifyEnv, evaluate, initial_obs, rollout  # noqa: E402
from nn import MLP  # noqa: E402


def ok(name):
    print("ok ", name)


def test_build_instances():
    """채점·탐지 기록 형식에서 사례를 만들고, 빠진 조합을 곱 구조로 채우는지."""
    tests, dets = [], []
    p = {"prompt": 0.8, "prompt1a": 0.6, "prompt1c": 0.4, "prompt1p": 0.2, "prompt2ac": 0.3}
    for t in range(3):
        for v, rate in p.items():
            for s in range(5):
                tests.append({"task_id": f"H/{t}", "variant": v, "sample": s, "status": "passed" if s < rate * 5 else "x"})
            for d in "acp":
                dets.append({"task_id": f"H/{t}", "variant": v, "defect": d, "text": "70" if d in v[6:] else "20"})
    data = build_instances(tests, dets)
    inst = data["instances"]
    assert len(inst) == 3 * len(p)
    x = next(i for i in inst if i["variant"] == "prompt2ac")
    assert set(x["pass_by"]) == set(ALL_SUBSETS)
    assert abs(x["pass_by"]["ac"] - 0.4) < 1e-9, "측정된 조합은 측정값을 써야 한다"
    assert abs(x["pass_by"]["ap"] - 0.8 * (0.6 / 0.8) * (0.2 / 0.8)) < 1e-9, "없는 조합은 곱 구조"
    assert "ap" in x["filled"] and "ac" not in x["filled"]
    assert x["scores"] == [70.0, 70.0, 20.0] and x["defects"] == "ac"
    ok("build_instances")


def test_env_and_dp():
    inst = synthetic(80, seed=3)["instances"]
    train, test = split_by_task(inst, 0)
    assert not ({x["task_id"] for x in train} & {x["task_id"] for x in test}), "문제 단위로 나뉘어야 한다"
    c, B, nb = 0.05, 3, 3
    dp, _ = P.fit_dp(train, c, B, nb)
    voi, _ = P.fit_voi(train, c, B, nb)
    r_dp = evaluate(dp, train, c, B)["return"]
    for name, pol in (("never", P.never), ("ask_all", P.ask_all), ("voi", voi)):
        assert r_dp >= evaluate(pol, train, c, B)["return"] - 1e-9, f"학습 데이터에서 DP가 {name}보다 낮다"
    assert P.oracle_return(train, c, B)["return"] >= r_dp - 1e-9, "오라클은 상한이어야 한다"
    # 질문 비용이 아주 크면 DP는 묻지 않는다
    dp_big, _ = P.fit_dp(train, 10.0, B, nb)
    assert all(rollout(dp_big, x, 10.0, B)[2] == 0 for x in train)
    # 질문 한도 1이면 한 번만 묻는다
    assert all(rollout(P.ask_all, x, c, 1)[2] == 1 for x in train)
    # 질문 결과: 결함이 있는 종류를 물으면 해결, 없으면 1
    x = next(i for i in train if i["defects"] == "a")
    env = ClarifyEnv([x], c, B)
    o = env.reset()
    o, r, done = env.step(0)
    assert o.status == (2, 0, 0) and r == -c and not done
    o, r, done = env.step(1)
    assert o.status == (2, 1, 0)
    assert not o.valid()[0] and not o.valid()[1] and o.valid()[2] and o.valid()[SUBMIT]
    assert initial_obs(x, 0).valid().tolist() == [False, False, False, True]
    ok("env, DP 최적성, 오라클 상한")


def test_tabular_converges_to_dp():
    """같은 상태 표현을 쓰는 Q-learning은 학습 데이터에서 DP 최적해에 다가가야 한다."""
    inst = synthetic(40, seed=5)["instances"]
    c, B = 0.05, 3
    dp, _ = P.fit_dp(inst, c, B, 3)
    target = evaluate(dp, inst, c, B)["return"]
    ag = make_agent("qlearning", {"lr": 0.002, "n_bins": 3}, 0)
    env = ClarifyEnv(inst, c, B, seed=1)
    n = 150_000
    for e in range(n):
        ag.train_episode(env, e / n)
    got = evaluate(ag.greedy, inst, c, B)["return"]
    assert target - got < 0.02, f"Q-learning {got:.4f} 가 DP {target:.4f} 에서 너무 멀다"
    ok(f"Q-learning 수렴 (DP {target:.4f}, Q {got:.4f})")


def test_mlp_gradient():
    rng = np.random.default_rng(0)
    net = MLP([5, 7, 3], rng)
    x = rng.normal(size=(4, 5))
    w = rng.normal(size=(4, 3))
    out, acts = net.forward(x)
    grads = net.backward(acts, w)  # 손실 = sum(out * w)
    for p, g in zip(net.params(), grads):
        idx = tuple(rng.integers(s) for s in p.shape)
        old = p[idx]
        p[idx] = old + 1e-6
        up = (net.forward(x)[0] * w).sum()
        p[idx] = old - 1e-6
        down = (net.forward(x)[0] * w).sum()
        p[idx] = old
        assert abs((up - down) / 2e-6 - g[idx]) < 1e-4
    ok("신경망 기울기 수치 검사")


def test_reinforce_logit_gradient():
    """REINFORCE 로짓 기울기 vs 수치 미분."""
    ag = Reinforce(entropy=0.05)
    rng = np.random.default_rng(1)
    z = rng.normal(size=4)
    mask = np.array([True, False, True, True])
    a, adv, beta = 2, 0.7, 0.05

    def loss(z):
        p = ag._probs(z[None], mask[None])[0]
        logp = np.where(mask, np.log(np.where(p > 0, p, 1.0)), 0.0)
        return -adv * logp[a] + beta * (p * logp).sum()

    p = ag._probs(z[None], mask[None])[0]
    logp = np.where(mask, np.log(np.where(p > 0, p, 1.0)), 0.0)
    H = -(p * logp).sum()
    onehot = np.eye(4)[a]
    g = np.where(mask, -adv * (onehot - p) + beta * p * (logp + H), 0.0)
    for j in np.flatnonzero(mask):
        e = np.zeros(4)
        e[j] = 1e-6
        assert abs((loss(z + e) - loss(z - e)) / 2e-6 - g[j]) < 1e-6
    ok("REINFORCE 기울기 수치 검사")


def test_runner_and_plots():
    with tempfile.TemporaryDirectory() as tmp:
        for name, seed in (("main", 1), ("other", 2)):
            json.dump(synthetic(60, seed=seed), open(os.path.join(tmp, f"{name}.json"), "w"))
        out = os.path.join(tmp, "out")
        cmd = [sys.executable, os.path.join(ROOT, "rl", "experiment.py"), "--instances", os.path.join(tmp, "main.json"),
               "--transfer", "other=" + os.path.join(tmp, "other.json"), "--out", out, "--quick", "--workers", "2",
               "--c-values", "0.05,0.2", "--user-noise", "0.2"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        assert os.path.exists(os.path.join(out, "models", "dqn_c0.05_seed0.npz"))
        rows = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"), encoding="utf-8")]
        assert all(r["noise"] == 0.2 for r in rows)
        # 저장한 가중치를 다시 불러와 평가하면 학습 직후 기록한 값과 같아야 한다
        for algo in ("dqn", "reinforce"):
            r = subprocess.run([sys.executable, os.path.join(ROOT, "rl", "eval_model.py"), "--model",
                                os.path.join(out, "models", f"{algo}_c0.05_seed0.npz"), "--instances",
                                os.path.join(tmp, "main.json"), "--user-noise", "0.2"], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-2000:]
            assert "과 일치" in r.stdout, r.stdout
        r = subprocess.run([sys.executable, os.path.join(ROOT, "rl", "plots.py"), "--results",
                            os.path.join(out, "results.jsonl"), "--out", os.path.join(out, "fig")],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        files = set(os.listdir(os.path.join(out, "fig")))
        need = {"fig_learning_curves.png", "fig_c_regret.png", "fig_c_asks.png", "fig_hparam.png",
                "fig_policy_first_action.png", "tables.md", "table_main.csv"}
        assert need <= files, need - files
    ok("실행기, 저장한 모델 다시 평가, 그림 전 과정")


def test_noisy_user():
    """사용자가 확률 noise로 '문제없다'고 잘못 답하는 환경."""
    inst = synthetic(60, seed=7)["instances"]
    train, _ = split_by_task(inst, 0)
    c, B = 0.05, 3
    # 환경: noise=1이면 결함이 있어도 항상 '없음'(1)으로 기록되고 해결되지 않는다
    x = next(i for i in train if i["defects"] == "a")
    env = ClarifyEnv([x], c, B, noise=1.0)
    env.reset()
    o, _, _ = env.step(0)
    assert o.status == (1, 0, 0)
    # 정확한 평가 = 무작위 사용자와의 시뮬레이션 평균
    noise = 0.3
    pol = P.make_threshold(50)
    exact = evaluate(pol, train, c, B, noise)["return"]
    env = ClarifyEnv(train, c, B, seed=3, noise=noise)
    total, n = 0.0, 100_000
    for _ in range(n):
        o, done = env.reset(), False
        while not done:
            o, r, done = env.step(pol(o))
            total += r
    mc = total / n
    assert abs(exact - mc) < 0.006, f"정확한 평가 {exact:.4f} vs 시뮬레이션 {mc:.4f}"
    # 잡음이 있어도 DP는 학습 데이터에서 같은 상태 표현의 규칙 이상, Oracle은 DP 이상
    for noise in (0.1, 0.3):
        dp, _ = P.fit_dp(train, c, B, 3, noise=noise)
        voi, _ = P.fit_voi(train, c, B, 3, noise=noise)
        r_dp = evaluate(dp, train, c, B, noise)["return"]
        for name, pol in (("never", P.never), ("ask_all", P.ask_all), ("voi", voi)):
            assert r_dp >= evaluate(pol, train, c, B, noise)["return"] - 1e-9, f"noise {noise}: DP < {name}"
        assert P.oracle_return(train, c, B, noise)["return"] >= r_dp - 1e-9
    # 항상 틀리는 사용자: 묻는 것은 비용뿐이므로 DP도 Oracle도 묻지 않는다
    dp, _ = P.fit_dp(train, c, B, 3, noise=1.0)
    assert evaluate(dp, train, c, B, 1.0)["asks"] == 0
    assert P.oracle_return(train, c, B, 1.0)["asks"] == 0
    ok(f"잡음 섞인 사용자 (정확한 평가 {exact:.4f}, 시뮬레이션 {mc:.4f})")


def test_rank_normalize():
    """점수를 백분위로 바꾸면 단조 변환된 점수 척도 차이가 사라지고, 같은 정책은 같은 성능을 낸다."""
    inst = synthetic(60, seed=5)["instances"]
    shifted = [{**x, "scores": [0.4 * s + 58 for s in x["scores"]]} for x in inst]  # 척도만 다른 LLM
    train, test = split_by_task(inst, 0)
    ids = {x["task_id"] for x in train}
    s_train = [x for x in shifted if x["task_id"] in ids]
    s_test = [x for x in shifted if x["task_id"] not in ids]
    before = [list(x["scores"]) for x in test]
    a, b = rank_normalize(train, test), rank_normalize(s_train, s_test)
    assert [x["scores"] for x in test] == before  # 원래 사례는 바꾸지 않는다
    assert all(np.allclose(x["scores"], y["scores"]) for x, y in zip(a, b))
    pct = np.array([x["scores"] for x in rank_normalize(train, train)])
    assert pct.min() >= 0 and pct.max() <= 100 and abs(pct.mean() - 50) < 1
    # 순서 보존: 점수가 높으면 백분위도 높거나 같다
    raw = np.array([x["scores"][0] for x in test])
    new = np.array([x["scores"][0] for x in a])
    order = np.argsort(raw, kind="stable")
    assert np.all(np.diff(new[order]) >= -1e-12)
    # 원 점수로 학습한 DP는 척도가 다른 LLM에서 손해를 보고, 백분위로 학습하면 손해가 없다
    c, B = 0.05, 3
    dp_raw, _ = P.fit_dp(train, c, B, 3)
    dp_pct, _ = P.fit_dp(rank_normalize(train, train), c, B, 3)
    own = evaluate(dp_pct, a, c, B)["return"]
    moved_pct = evaluate(dp_pct, b, c, B)["return"]
    moved_raw = evaluate(dp_raw, s_test, c, B)["return"]
    assert abs(own - moved_pct) < 1e-12 and moved_raw < moved_pct
    ok(f"점수 백분위 정규화 (옮긴 DP: 원 점수 {moved_raw:.4f}, 백분위 {moved_pct:.4f})")


if __name__ == "__main__":
    test_build_instances()
    test_env_and_dp()
    test_mlp_gradient()
    test_reinforce_logit_gradient()
    test_tabular_converges_to_dp()
    test_noisy_user()
    test_rank_normalize()
    test_runner_and_plots()
    print("모든 RL 점검을 통과했습니다.")
