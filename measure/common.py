"""측정 스크립트 공통 함수 (입출력, 코드 추출, 채점 파일 생성)."""
from __future__ import annotations

import ast
import json
import os
import random
import re
import threading

# 변형 -> 결함 (a 모호함, c 모순, p 누락)
# "prompt"는 결함이 없는 원본 명세다.
VARIANT_DEFECTS = {
    "prompt": "",
    "prompt1a": "a",
    "prompt1c": "c",
    "prompt1p": "p",
    "prompt2ac": "ac",
    "prompt2ap": "ap",
    "prompt2cp": "cp",
    "prompt3acp": "acp",
}
VARIANTS = list(VARIANT_DEFECTS)
DEFECT_TYPES = ["a", "c", "p"]


# --- 파일 입출력
def load_env_file(path: str = ".env") -> None:
    """.env 파일의 KEY=VALUE 줄을 환경 변수로 올린다(이미 있는 값은 건드리지 않는다)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def read_jsonl(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class JsonlWriter:
    """여러 스레드에서 한 줄씩 안전하게 덧붙이는 JSONL 기록기."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._f = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()

    def close(self) -> None:
        self._f.close()


# --- 문제 선택
def select_problems(problems: list[dict], limit: int | None, seed: int = 0) -> list[dict]:
    """시범 실행용으로 문제 일부를 고른다. 같은 limit과 seed면 항상 같은 문제가 나온다."""
    if not limit or limit >= len(problems):
        return problems
    rng = random.Random(seed)
    chosen = set(rng.sample(range(len(problems)), limit))
    return [p for i, p in enumerate(problems) if i in chosen]


def iter_prompts(problems: list[dict], variants: list[str] | None = None):
    """(문제, 명세 종류, 명세 본문)을 차례로 낸다. 해당 변형이 없는 문제는 건너뛴다."""
    for prob in problems:
        for variant in variants or VARIANTS:
            text = prob["prompts"].get(variant)
            if text:
                yield prob, variant, text


# --- 코드 추출
_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_OPEN_FENCE = re.compile(r"```[^\n]*\n(.*)", re.DOTALL)


def extract_code(response: str) -> str:
    """응답에서 첫 번째 코드 블록을 꺼낸다. 블록이 없으면 응답 전체를 코드로 본다."""
    m = _FENCE.search(response)
    if m:
        return m.group(1)
    m = _OPEN_FENCE.search(response)  # 닫는 ```가 잘린 경우
    if m:
        return m.group(1)
    return response


def parse_score(text: str):
    """의심 점수 응답 -> 0-100 정수. 못 읽으면 None.

    첫 줄이 숫자로 시작하면 그 숫자. 아니면 마지막 줄이 숫자로 끝나거나(짧은 꼬리 허용),
    짧고 숫자가 하나뿐일 때 그 숫자.
    """
    lines = [l.strip().strip("*`#>").strip() for l in (text or "").strip().splitlines()]
    lines = [l for l in lines if l]
    if not lines:
        return None
    m = re.match(r"\d+\b", lines[0])
    if m:
        value = int(m.group())
    else:
        last = re.sub(r"\s*(/\s*100|out of 100)", "", lines[-1], flags=re.I)
        end = re.search(r"(\d+)\D{0,3}$", last)
        nums = re.findall(r"\d+", last)
        if end:
            value = int(end.group(1))
        elif len(nums) == 1 and len(last) <= 40:
            value = int(nums[0])
        else:
            return None
    return max(0, min(100, value))


# --- 테스트 프로그램 조립
_IMPORT_LINE = re.compile(r"(import\s+\S|from\s+\S+\s+import\s)")


def prompt_prelude(prompt_text: str, entry_point: str) -> str:
    """명세에 들어 있던 import와 보조 함수를 돌려준다."""
    try:
        tree = ast.parse(prompt_text)
    except SyntaxError:
        # 변형 명세는 문법 오류가 있을 수 있음
        # 이때는 들여쓰기 없는 import 줄만 건진다.
        lines = [ln for ln in prompt_text.splitlines() if _IMPORT_LINE.match(ln)]
        return "\n".join(lines) + ("\n" if lines else "")

    parts = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            parts.append(ast.get_source_segment(prompt_text, node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in (entry_point, "candidate"):
                continue  # 풀어야 할 함수의 빈 틀은 넣지 않는다
            parts.append(ast.get_source_segment(prompt_text, node))
    parts = [p for p in parts if p]
    return "\n\n".join(parts) + ("\n" if parts else "")


def spec_function_name(prompt_text: str):
    """명세에서 구현할 함수 이름 (마지막 최상위 def)."""
    names = re.findall(r"^def (\w+)\(", prompt_text or "", re.M)
    return names[-1] if names else None


def normalize_solution(code: str, entry_point: str, spec_name: str | None = None) -> str:
    """변형 명세의 함수 이름을 원래 이름으로 연결한다.

    candidate(...)는 원래 이름으로 치환 (HumanEvalComm 공식 평가와 동일).
    변형이 이름 자체를 바꾼 경우(예: rescale_to_unit -> rescale) 원래 이름이 없으면 별칭을 붙인다.
    """
    code = code.replace("candidate(", entry_point + "(")
    if spec_name and spec_name not in (entry_point, "candidate"):
        has_spec = re.search(rf"^\s*def {re.escape(spec_name)}\(", code, re.M)
        has_entry = re.search(rf"^\s*def {re.escape(entry_point)}\(", code, re.M)
        if has_spec and not has_entry:
            code += f"\n\n{entry_point} = {spec_name}\n"
    return code


_MAIN_TEMPLATE = '''\
import builtins as _b
import sys as _sys

try:  # 메모리, 파일 크기 제한 (리눅스)
    import resource as _resource
    _resource.setrlimit(_resource.RLIMIT_AS, (2 << 30, 2 << 30))
    _resource.setrlimit(_resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
except Exception:
    pass

# from sol import * 로 이름이 덮어써지지 않게 채점기 이름은 _ 로 시작
_ENTRY = {entry!r}
try:
    import sol as _sol
except BaseException as _e:  # 문법 오류, import 중 예외, exit() 호출 등
    _sys.stderr.write("HARNESS_IMPORT_ERROR %s\\n" % _b.type(_e).__name__)
    _sys.exit(4)
if not _b.hasattr(_sol, _ENTRY):
    _sys.stderr.write("HARNESS_NO_ENTRY_POINT\\n")
    _sys.exit(3)
from sol import *  # 테스트가 명세의 보조 함수를 쓰는 문제가 있다

{test}

try:
    check(_b.getattr(_sol, _ENTRY))
except _b.AssertionError:
    _sys.stderr.write("HARNESS_WRONG_ANSWER\\n")
    _sys.exit(5)
except _b.BaseException as _e:
    _sys.stderr.write("HARNESS_RUNTIME_ERROR %s\\n" % _b.type(_e).__name__)
    _sys.exit(6)
_sys.stdout.write("\\n{sentinel}\\n")
_sys.exit(0)
'''


def build_files(prompt_text: str, code: str, entry_point: str, test: str, sentinel: str) -> dict:
    """한 풀이를 채점할 파일 두 개를 만든다."""
    sol = prompt_prelude(prompt_text, entry_point) + "\n" + normalize_solution(code, entry_point, spec_function_name(prompt_text)) + "\n"
    main = _MAIN_TEMPLATE.format(entry=entry_point, test=test, sentinel=sentinel)
    return {"sol.py": sol, "main.py": main}
