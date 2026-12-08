"""가짜 API 서버로 측정 전 과정 테스트."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "measure"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mock_server  # noqa: E402
from common import iter_prompts, read_jsonl, select_problems  # noqa: E402

PY = [sys.executable] + (["-I"] if sys.flags.isolated else [])


def run(script: str, *args: str, env: dict, expect: int = 0) -> str:
    cmd = PY + [os.path.join(ROOT, "measure", script), *args]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != expect:
        print(proc.stdout, proc.stderr)
        raise SystemExit(f"{script}: 종료 코드 {proc.returncode} (기대 {expect})")
    return proc.stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/problems.jsonl")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--docker", action="store_true")
    args = ap.parse_args()

    server = mock_server.start(args.data)
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    env = dict(os.environ, LLM_BASE_URL=base_url, LLM_API_KEY="test-key")
    problems = select_problems(read_jsonl(args.data), args.limit)
    prompts = list(iter_prompts(problems))
    n_samples = 2
    common_args = ["--data", args.data, "--model", "mock-model", "--price-in", "1", "--price-out", "1"]
    if args.limit:
        common_args += ["--limit", str(args.limit)]

    with tempfile.TemporaryDirectory() as tmp:
        gen, det, tests = (os.path.join(tmp, n) for n in ("gen.jsonl", "det.jsonl", "tests.jsonl"))

        # 1) 잘못된 키: 재시도 없이 곧바로 멈춰야 한다.
        out = run("generate.py", *common_args, "--out", gen, "--n-samples", "1", env=dict(env, LLM_API_KEY="wrong"), expect=2)
        assert "API 오류로 중단" in out and not read_jsonl(gen), out
        print("ok  잘못된 키에서 즉시 중단")

        # 2) 예산 한도: 중간에 멈추고, 다시 실행하면 남은 부분만 이어서 한다.
        gen_args = [*common_args, "--out", gen, "--n-samples", str(n_samples), "--temperature", "0.8"]
        out = run("generate.py", *gen_args, "--max-usd", "0.0005", env=env, expect=2)
        partial = len(read_jsonl(gen))
        assert "예산 한도" in out and 0 < partial < len(prompts) * n_samples, (partial, out)
        out = run("generate.py", *gen_args, env=env)
        records = read_jsonl(gen)
        keys = {(r["task_id"], r["variant"], r["sample"]) for r in records}
        assert len(records) == len(keys) == len(prompts) * n_samples, (len(records), len(keys))
        assert f"{partial}건은 이미 있어" in out, out
        print(f"ok  예산 한도에서 중단({partial}건) 후 이어하기, 총 {len(records)}건, 중복 없음")

        # 3) 결함 의심 점수
        run("detect.py", *common_args, "--out", det, env=env)
        assert len(read_jsonl(det)) == len(prompts) * 3
        print(f"ok  결함 의심 점수 {len(prompts) * 3}건")

        # 4) 채점: 모의 서버가 정한 응답 형태마다 기대한 분류가 나와야 한다.
        exec_args = [] if args.docker else ["--no-docker", "--unsafe-allow-host-exec"]
        run("run_tests.py", "--data", args.data, "--generations", gen, "--out", tests, "--timeout", "3", *exec_args, env=env)
        by_text = {(p["task_id"], v): t for p, v, t in prompts}
        wrong = []
        for r in read_jsonl(tests):
            # 본문이 같은 변형은 구분 불가 -> 본문 기준 기대값
            canned_variant = mock_server.Handler.prompts[by_text[(r["task_id"], r["variant"])]][1]
            if r["status"] not in mock_server.EXPECTED[canned_variant]:
                wrong.append((r["task_id"], r["variant"], canned_variant, r["status"], r["detail"]))
        assert not wrong, wrong[:10]
        print(f"ok  채점 분류 {len(read_jsonl(tests))}건 모두 기대와 일치")

        # 5) 요약
        print(run("summarize.py", "--tests", tests, "--detections", det, "--generations", gen, env=env))
    server.shutdown()
    print("모든 점검을 통과했습니다.")


if __name__ == "__main__":
    main()
