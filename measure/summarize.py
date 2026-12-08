"""통과율, 결함별 위험 q, 의심 점수 AUC, 곱 구조 검증."""
from __future__ import annotations

import argparse
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEFECT_TYPES, VARIANTS, parse_score, read_jsonl  # noqa: E402

N_BOOT = 2000


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def boot_ci(task_ids: list, stat, seed: int = 0):
    """문제를 복원 추출하며 stat(문제 목록)을 다시 계산해 95% 구간을 낸다."""
    if len(task_ids) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    vals = []
    for _ in range(N_BOOT):
        sample = [task_ids[rng.randrange(len(task_ids))] for _ in task_ids]
        v = stat(sample)
        if v == v:  # NaN 제외
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    vals.sort()
    return vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]


def fmt(x, signed=False):
    if x != x:
        return "  n/a"
    return f"{x:+.3f}" if signed else f"{x:.3f}"


def auc(pos: list, neg: list) -> float:
    """양성 점수가 음성 점수보다 클 확률(같으면 0.5). 0.5면 구분 못 함, 1.0이면 완벽히 구분."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", required=True, help="run_tests.py 결과")
    ap.add_argument("--detections", help="detect.py 결과")
    ap.add_argument("--generations", help="generate.py 결과(잘린 응답 수를 세는 데 쓴다)")
    args = ap.parse_args()

    tests = read_jsonl(args.tests)
    if not tests:
        raise SystemExit(f"{args.tests} 가 비어 있습니다.")
    # f[문제][명세 종류] = 그 명세에서 생성한 코드 중 통과한 비율
    outcomes = defaultdict(lambda: defaultdict(list))
    status = defaultdict(Counter)
    for r in tests:
        outcomes[r["task_id"]][r["variant"]].append(1.0 if r["status"] == "passed" else 0.0)
        status[r["variant"]][r["status"]] += 1
    f = {t: {v: mean(xs) for v, xs in d.items()} for t, d in outcomes.items()}
    present = [v for v in VARIANTS if any(v in d for d in f.values())]

    def tasks_with(*variants):
        return sorted(t for t, d in f.items() if all(v in d for v in variants))

    def rate(variant):
        return lambda tasks: mean([f[t][variant] for t in tasks])

    n_samples = Counter(len(xs) for d in outcomes.values() for xs in d.values())
    print(f"모델: {tests[0].get('model')}   문제 {len(f)}개   명세당 생성 횟수: {dict(n_samples)}")

    print("\n[1, 2] 명세 종류별 통과율 (delta = 같은 문제에서 원본과의 차이)")
    print(f"{'variant':<11}{'n_prob':>7}{'pass':>8}{'CI95':>18}{'delta':>9}{'CI95':>19}")
    for v in present:
        ts = tasks_with(v)
        lo, hi = boot_ci(ts, rate(v))
        line = f"{v:<11}{len(ts):>7}{fmt(rate(v)(ts)):>8}{'[' + fmt(lo) + ', ' + fmt(hi) + ']':>18}"
        if v != "prompt" and "prompt" in present:
            tp = tasks_with(v, "prompt")
            diff = lambda tasks, v=v: mean([f[t][v] - f[t]["prompt"] for t in tasks])  # noqa: E731
            dlo, dhi = boot_ci(tp, diff)
            line += f"{fmt(diff(tp), True):>9}{'[' + fmt(dlo, True) + ', ' + fmt(dhi, True) + ']':>19}"
        print(line)
    print("  delta의 구간이 0을 포함하지 않고 음수면, 그 결함은 통과율을 실제로 떨어뜨린다고 볼 수 있다.")

    print("\n[3] 결함 유형별 위험: 그 결함 하나를 가정으로 넘겼을 때 통과가 줄어드는 비율")
    print("    q = 1 - pass(결함 하나) / pass(원본)")
    for d in DEFECT_TYPES:
        v = "prompt1" + d
        ts = tasks_with(v, "prompt") if v in present and "prompt" in present else []
        if not ts:
            continue

        def q(tasks, v=v):
            base = rate("prompt")(tasks)
            return 1 - rate(v)(tasks) / base if base > 0 else float("nan")

        lo, hi = boot_ci(ts, q)
        print(f"  q_{d} = {fmt(q(ts))}  CI95 [{fmt(lo)}, {fmt(hi)}]  (문제 {len(ts)}개)")

    print("\n[3-2] 결함이 겹칠 때: 실제 통과율과 '전부 맞아야 통과' 가정의 예측값 비교")
    print("    예측 = pass(결함 x) * pass(결함 y) / pass(원본)")
    for v2 in ("prompt2ac", "prompt2ap", "prompt2cp"):
        x, y = "prompt1" + v2[-2], "prompt1" + v2[-1]
        ts = tasks_with("prompt", x, y, v2) if all(k in present for k in ("prompt", x, y, v2)) else []
        if not ts:
            continue

        def gap(tasks, x=x, y=y, v2=v2):
            base = rate("prompt")(tasks)
            if base <= 0:
                return float("nan")
            return rate(v2)(tasks) - rate(x)(tasks) * rate(y)(tasks) / base

        pred = rate(x)(ts) * rate(y)(ts) / rate("prompt")(ts) if rate("prompt")(ts) > 0 else float("nan")
        lo, hi = boot_ci(ts, gap)
        print(
            f"  {v2:<10} 실제 {fmt(rate(v2)(ts))}  예측 {fmt(pred)}  "
            f"차이 {fmt(gap(ts), True)} CI95 [{fmt(lo, True)}, {fmt(hi, True)}]  (문제 {len(ts)}개)"
        )
    print("  차이의 구간이 0을 포함하면 곱 구조와 어긋난다고 말할 근거가 없다.")

    print("\n[점검] 실패 원인 분포 (채점 과정의 문제인지 요구사항 이해의 문제인지)")
    kinds = sorted({s for c in status.values() for s in c})
    print(f"{'variant':<11}" + "".join(f"{k:>16}" for k in kinds))
    for v in present:
        total = sum(status[v].values())
        print(f"{v:<11}" + "".join(f"{status[v][k] / total:>16.3f}" for k in kinds))
    print("  no_entry_point, syntax_error, import_error 비율이 높으면 코드 추출이나 지시문을 먼저 손봐야 한다.")

    if args.generations:
        gens = read_jsonl(args.generations)
        cut = sum(1 for g in gens if g.get("finish_reason") == "length")
        print(f"\n[점검] 길이 제한으로 잘린 응답: {cut}/{len(gens)}건" + ("  -> --max-tokens 를 늘리세요." if cut else ""))

    if args.detections:
        dets = read_jsonl(args.detections)
        print("\n[4] 결함 의심 점수가 결함 유무를 가르는 정도 (AUC: 0.5 = 구분 못 함, 1.0 = 완벽)")
        print(f"{'defect':<8}{'AUC':>7}{'n_pos':>7}{'n_neg':>7}{'mean_pos':>10}{'mean_neg':>10}{'unparsed':>10}")
        for d in DEFECT_TYPES:
            rows = [r for r in dets if r["defect"] == d]
            scored = [(parse_score(r["text"]), r["present"]) for r in rows]
            pos = [s for s, p in scored if s is not None and p]
            neg = [s for s, p in scored if s is not None and not p]
            bad = sum(1 for s, _ in scored if s is None)
            print(f"{d:<8}{fmt(auc(pos, neg)):>7}{len(pos):>7}{len(neg):>7}{mean(pos):>10.1f}{mean(neg):>10.1f}{bad:>10}")


if __name__ == "__main__":
    main()
