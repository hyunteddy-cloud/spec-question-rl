"""생성 코드를 Docker에서 HumanEval 테스트로 채점."""
from __future__ import annotations

import argparse
import ast
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import build_files, extract_code, read_jsonl  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def entry_function_only(prob: dict) -> str:
    """기준 풀이에서 채점 대상 함수만 떼어낸다(모델이 함수 하나만 답한 상황을 흉내 낸다)."""
    full = prob["original_prompt"] + prob["canonical_solution"]
    for node in ast.parse(full).body:
        if isinstance(node, ast.FunctionDef) and node.name == prob["entry_point"]:
            return ast.get_source_segment(full, node)
    raise ValueError(f"{prob['task_id']}: 기준 풀이에서 {prob['entry_point']} 를 찾지 못했습니다.")


def build_tasks(args, problems: dict) -> tuple[list[dict], list[dict]]:
    """채점할 작업 목록과, 결과에 붙일 식별 정보 목록을 만든다."""
    tasks, metas = [], []
    if args.selfcheck:
        for prob in problems.values():
            metas.append({"task_id": prob["task_id"], "variant": "prompt", "sample": 0, "model": "canonical"})
            code = entry_function_only(prob)
            tasks.append((prob, prob["prompts"]["prompt"], code))
    else:
        for rec in read_jsonl(args.generations):
            prob = problems.get(rec["task_id"])
            if prob is None:
                raise SystemExit(f"{rec['task_id']} 가 {args.data} 에 없습니다.")
            metas.append({k: rec[k] for k in ("task_id", "variant", "sample", "model")})
            tasks.append((prob, prob["prompts"][rec["variant"]], extract_code(rec["text"])))

    out = []
    for i, (prob, prompt_text, code) in enumerate(tasks):
        sentinel = "HARNESS_PASS_" + secrets.token_hex(8)
        files = build_files(prompt_text, code, prob["entry_point"], prob["test"], sentinel)
        out.append({"id": i, "files": files, "sentinel": sentinel})
    return out, metas


def run_in_docker(work: str, args) -> None:
    if shutil.which("docker") is None:
        raise SystemExit("docker 명령을 찾을 수 없습니다. Docker를 설치하거나 Docker가 있는 컴퓨터에서 실행하세요.")
    cmd = [
        "docker", "run", "--rm",
        "--network", "none",              # 네트워크 차단
        "--read-only",                    # 컨테이너 파일 시스템은 읽기 전용
        "--tmpfs", "/tmp:rw,size=512m",   # 임시 작업 공간만 쓰기 가능
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--pids-limit", "512",
        "--memory", args.memory,
        "--cpus", str(min(args.workers, os.cpu_count() or 1)),
        "-e", "TMPDIR=/tmp",
        "-v", f"{work}/in:/work:ro",
        "-v", f"{work}/out:/out:rw",
    ]
    if hasattr(os, "getuid"):
        cmd += ["--user", f"{os.getuid()}:{os.getgid()}"]
    cmd += [
        args.image, "python", "/work/inner_runner.py",
        "--tasks", "/work/tasks.jsonl", "--out", "/out/results.jsonl",
        "--workers", str(args.workers), "--timeout", str(args.timeout),
    ]
    subprocess.run(cmd, check=True)


def run_on_host(work: str, args) -> None:
    subprocess.run(
        [sys.executable, os.path.join(work, "in", "inner_runner.py"),
         "--tasks", os.path.join(work, "in", "tasks.jsonl"),
         "--out", os.path.join(work, "out", "results.jsonl"),
         "--workers", str(args.workers), "--timeout", str(args.timeout)],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/problems.jsonl")
    ap.add_argument("--generations", help="generate.py 가 만든 파일")
    ap.add_argument("--out", help="채점 결과를 쓸 파일")
    ap.add_argument("--selfcheck", action="store_true", help="기준 풀이를 채점해 채점기 자체를 점검한다")
    ap.add_argument("--image", default="python:3.12-slim")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=10.0, help="풀이 하나의 제한 시간(초)")
    ap.add_argument("--memory", default="4g")
    ap.add_argument("--no-docker", action="store_true", help="Docker 없이 이 컴퓨터에서 직접 실행(--selfcheck 전용)")
    ap.add_argument(
        "--unsafe-allow-host-exec",
        action="store_true",
        help="LLM이 만든 코드를 격리 없이 실행하는 것을 허용(권하지 않음)",
    )
    args = ap.parse_args()

    if not args.selfcheck and not (args.generations and args.out):
        raise SystemExit("--generations 와 --out 을 주거나, --selfcheck 를 쓰세요.")
    if args.no_docker and not args.selfcheck and not args.unsafe_allow_host_exec:
        raise SystemExit(
            "LLM이 만든 코드는 Docker 안에서만 실행합니다. "
            "--no-docker 는 --selfcheck 와 함께 쓰거나, 위험을 감수한다면 --unsafe-allow-host-exec 를 더하세요."
        )
    if args.out and os.path.exists(args.out):
        raise SystemExit(f"{args.out} 이 이미 있습니다. 지우거나 다른 이름을 쓰세요.")

    problems = {p["task_id"]: p for p in read_jsonl(args.data)}
    if not problems:
        raise SystemExit(f"{args.data} 에 문제가 없습니다. 먼저 measure/prepare_data.py 를 실행하세요.")
    tasks, metas = build_tasks(args, problems)
    print(f"채점 대상 {len(tasks)}건", flush=True)

    work = tempfile.mkdtemp(prefix="clarify_tests_")
    try:
        os.makedirs(os.path.join(work, "in"))
        os.makedirs(os.path.join(work, "out"))
        os.chmod(work, 0o755)
        shutil.copy(os.path.join(HERE, "inner_runner.py"), os.path.join(work, "in", "inner_runner.py"))
        with open(os.path.join(work, "in", "tasks.jsonl"), "w", encoding="utf-8") as f:
            for t in tasks:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        if args.no_docker:
            print("주의: Docker 없이 이 컴퓨터에서 직접 실행합니다.", flush=True)
            run_on_host(work, args)
        else:
            run_in_docker(work, args)
        results = {r["id"]: r for r in read_jsonl(os.path.join(work, "out", "results.jsonl"))}
    finally:
        shutil.rmtree(work, ignore_errors=True)

    if len(results) != len(tasks):
        raise SystemExit(f"결과가 {len(results)}건뿐입니다(기대 {len(tasks)}건). 채점이 중간에 끊겼습니다.")

    records = []
    for i, meta in enumerate(metas):
        r = results[i]
        records.append({**meta, "status": r["status"], "detail": r["detail"], "seconds": r["seconds"]})

    counts: dict = {}
    for rec in records:
        counts[rec["status"]] = counts.get(rec["status"], 0) + 1
    print("결과:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    if args.selfcheck:
        failed = [r for r in records if r["status"] != "passed"]
        if failed:
            print(f"기준 풀이 {len(failed)}개가 통과하지 못했습니다. 채점기나 데이터를 먼저 확인해야 합니다:")
            for r in failed:
                print(f"  {r['task_id']}: {r['status']} {r['detail']}")
            raise SystemExit(1)
        print("기준 풀이가 모두 통과했습니다. 채점기를 써도 됩니다.")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{args.out} 에 저장했습니다.")


if __name__ == "__main__":
    main()
