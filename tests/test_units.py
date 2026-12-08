"""측정 코드 단위 테스트."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "measure"))
import inner_runner  # noqa: E402
import prepare_data  # noqa: E402
from common import build_files, extract_code, parse_score, prompt_prelude, select_problems  # noqa: E402

TEST = "def check(candidate):\n    assert candidate([1, 2]) == 3\n"


def grade(prompt: str, code: str, entry: str = "total", timeout: float = 3.0) -> dict:
    files = build_files(prompt, code, entry, TEST, "SENTINEL_OK")
    return inner_runner.run_one({"id": 0, "files": files, "sentinel": "SENTINEL_OK"}, timeout)


def test_extract_code():
    assert extract_code("text\n```python\nx = 1\n```\nmore\n```python\ny = 2\n```") == "x = 1\n"
    assert extract_code("```\nx = 1\n```") == "x = 1\n"
    assert extract_code("```python\nx = 1\n") == "x = 1\n"  # 닫는 표시가 잘린 응답
    assert extract_code("def f():\n    return 1\n") == "def f():\n    return 1\n"  # 코드 블록 없이 코드만 온 응답


def test_parse_score():
    assert parse_score("85") == 85 and parse_score("Score: 120.") == 100 and parse_score("none") is None
    assert parse_score("30\n\nThe description is somewhat ambiguous, e.g. range(1, n)") == 30
    assert parse_score('The description says "range(1, 2*n)" which is ambiguous.\n\n**75**') == 75
    assert parse_score("Score: 60/100") == 60
    assert parse_score('The examples resolve range(1, 2*n) for n=3, so it is clear.') is None
    assert parse_score("") is None
    assert parse_score("Looking at the examples, I need to check.\n\nOverall I'd rate this 70.") == 70
    assert parse_score("Looking at the examples, I need to") is None
    assert parse_score("Some reasoning.\nRating: 85 out of 100") == 85


def test_prelude():
    ok = "from typing import List\nK = 2\n\ndef helper(x):\n    return x * K\n\ndef total(xs: List[int]) -> int:\n    \"\"\"doc\"\"\"\n"
    pre = prompt_prelude(ok, "total")
    assert "from typing import List" in pre and "def helper" in pre and "K = 2" in pre and "def total" not in pre
    broken = "from typing import List\n\n\ndef candidate(...) -> int:\n \"\"\" doc \"\"\"\n"
    assert prompt_prelude(broken, "total") == "from typing import List\n"


def test_grading():
    prompt = "from typing import List\n\n\ndef candidate(...) -> int:\n \"\"\" add \"\"\"\n"
    cases = {
        # import 누락, candidate 이름도 통과해야 함
        "def candidate(xs: List[int]) -> int:\n    return sum(xs)\n": "passed",
        "def total(xs):\n    return 0\n": "wrong_answer",
        "def total(xs):\n    return undefined_name\n": "runtime_error",
        "def other(xs):\n    return sum(xs)\n": "no_entry_point",
        "def total(xs):\n    return ((\n": "syntax_error",
        "import not_a_real_module\ndef total(xs):\n    return sum(xs)\n": "import_error",
        "def total(xs):\n    while True:\n        pass\n": "timeout",
        # 정상 종료인 척하는 경우를 통과로 세면 안 된다.
        "import sys\ndef total(xs):\n    sys.exit(0)\n": "runtime_error",
        "import os\ndef total(xs):\n    os._exit(0)\n": "crashed",
        # 출력이나 __main__ 블록은 채점에 영향 없어야 함
        "print('hello')\ndef total(xs):\n    print('x')\n    return sum(xs)\nif __name__ == '__main__':\n    input()\n": "passed",
    }
    # 풀이가 내장 함수나 채점기가 쓰는 이름을 덮어써도 채점은 그대로여야 한다.
    cases["sys = None\ndef type(x):\n    return 0\ndef getattr(*a):\n    return None\nENTRY = 'x'\ndef total(xs):\n    return xs[0] + xs[1]\n"] = "passed"
    for code, expected in cases.items():
        got = grade(prompt, code)
        assert got["status"] == expected, (code, got)


def test_resource_limits():
    if sys.platform != "linux":
        print("    (리눅스가 아니어서 건너뜀)")
        return
    hog = grade("", "def total(xs):\n    big = bytearray(3 << 30)\n    return sum(xs)\n")
    assert hog["status"] == "runtime_error" and hog["detail"] == "MemoryError", hog
    flood = grade("", "def total(xs):\n    while True:\n        print('x' * 1000)\n", timeout=20.0)
    assert flood["status"] in ("crashed", "runtime_error") and flood["seconds"] < 15, flood  # 출력 한도에 걸려 일찍 끝난다


def test_timeout_kills_children():
    if sys.platform != "linux":
        print("    (리눅스가 아니어서 건너뜀)")
        return
    marker = f"sleep 31.{os.getpid()}"
    code = f"import subprocess\ndef total(xs):\n    subprocess.Popen({marker.split()!r})\n    while True:\n        pass\n"
    assert grade("", code, timeout=2.0)["status"] == "timeout"
    time.sleep(0.5)
    left = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True).stdout.strip()
    assert not left, f"자식 프로세스가 남아 있습니다: {left}"


def test_child_env_hides_secrets():
    os.environ["LLM_API_KEY"] = "secret-value"
    env = inner_runner._child_env()
    assert "LLM_API_KEY" not in env and "secret-value" not in env.values()
    code = "import os\ndef total(xs):\n    return 3 if 'LLM_API_KEY' not in os.environ else -1\n"
    assert grade("", code)["status"] == "passed"


def test_select_problems():
    probs = [{"task_id": i} for i in range(50)]
    a, b = select_problems(probs, 10, seed=0), select_problems(probs, 10, seed=0)
    assert a == b and len(a) == 10 and select_problems(probs, None) == probs


def test_hf_pagination():
    pages = {
        0: {"rows": [{"row_idx": i, "row": {"name": f"HumanEval/{i}"}, "truncated_cells": []} for i in range(100)], "num_rows_total": 164},
        100: {"rows": [{"row_idx": i, "row": {"name": f"HumanEval/{i}"}, "truncated_cells": []} for i in range(100, 164)], "num_rows_total": 164},
    }
    original = prepare_data._get
    prepare_data._get = lambda url: json.dumps(pages[int(url.split("offset=")[1].split("&")[0])]).encode()
    try:
        rows = prepare_data.fetch_hf("x/y", "default", "train", [])
    finally:
        prepare_data._get = original
    assert len(rows) == 164 and rows[-1]["name"] == "HumanEval/163"


def test_renamed_function():
    """변형이 함수 이름을 바꾼 경우 (HumanEval/21: rescale_to_unit -> rescale)."""
    from common import normalize_solution, spec_function_name
    spec = "from typing import List\n\ndef rescale(numbers: List[float]) -> List[float]:\n    \"\"\"...\"\"\"\n"
    assert spec_function_name(spec) == "rescale"
    out = normalize_solution("def rescale(x):\n    return x\n", "rescale_to_unit", "rescale")
    assert out.rstrip().endswith("rescale_to_unit = rescale")
    same = normalize_solution("def rescale_to_unit(x):\n    return x\n", "rescale_to_unit", "rescale")
    assert "= rescale" not in same
    assert spec_function_name("def helper():\n    pass\n\ndef main_fn(x):\n    pass\n") == "main_fn"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok ", name)
    print("모든 단위 점검을 통과했습니다.")
