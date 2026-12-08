"""컨테이너 안에서 풀이를 하나씩 실행하고 결과 상태를 기록."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

def _child_env() -> dict:
    """풀이에 넘길 환경 변수. API 키 같은 값이 넘어가지 않도록 꼭 필요한 것만 고른다."""
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG") if k in os.environ}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    return env


def run_one(task: dict, timeout: float) -> dict:
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for name, content in task["files"].items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write(content)
        out_path, err_path = os.path.join(tmp, "_stdout"), os.path.join(tmp, "_stderr")
        with open(out_path, "wb") as out, open(err_path, "wb") as err:
            proc = subprocess.Popen(
                [sys.executable, "main.py"],
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                env=_child_env(),
                start_new_session=(os.name == "posix"),  # 시간 초과 시 자식이 만든 프로세스까지 함께 종료하려고
            )
            try:
                rc = proc.wait(timeout=timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL) if os.name == "posix" else proc.kill()
                except ProcessLookupError:
                    pass
                rc = proc.wait()
        stdout_tail = _tail(out_path)
        stderr_tail = _tail(err_path)

    if timed_out:
        status, detail = "timeout", ""
    elif rc == 0:
        lines = stdout_tail.strip().splitlines()
        if lines and lines[-1] == task["sentinel"]:
            status, detail = "passed", ""
        else:
            status, detail = "crashed", "exit 0 without finishing tests"
    else:
        status, detail = _classify(rc, stderr_tail)
    return {"id": task["id"], "status": status, "detail": detail, "seconds": round(time.time() - started, 3)}


def _tail(path: str, n: int = 4096) -> str:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - n))
        return f.read().decode("utf-8", "replace")


def _classify(rc: int, stderr_tail: str):
    marker = ""
    for line in reversed(stderr_tail.strip().splitlines()):
        if line.startswith("HARNESS_"):
            marker = line
            break
    if rc == 3 and marker.startswith("HARNESS_NO_ENTRY_POINT"):
        return "no_entry_point", ""
    if rc == 4 and marker.startswith("HARNESS_IMPORT_ERROR"):
        exc = marker.split(" ", 1)[1] if " " in marker else ""
        if exc in ("SyntaxError", "IndentationError", "TabError"):
            return "syntax_error", exc
        return "import_error", exc
    if rc == 5 and marker.startswith("HARNESS_WRONG_ANSWER"):
        return "wrong_answer", ""
    if rc == 6 and marker.startswith("HARNESS_RUNTIME_ERROR"):
        return "runtime_error", marker.split(" ", 1)[1] if " " in marker else ""
    return "crashed", f"exit {rc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=10.0)
    args = ap.parse_args()

    with open(args.tasks, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    lock = threading.Lock()
    done = 0
    with open(args.out, "a", encoding="utf-8") as out:

        def work(task):
            nonlocal done
            result = run_one(task, args.timeout)
            with lock:
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                done += 1
                if done % 200 == 0:
                    print(f"  {done}/{len(tasks)} 채점", flush=True)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(work, tasks))
    print(f"채점 {len(tasks)}건 완료", flush=True)


if __name__ == "__main__":
    main()
