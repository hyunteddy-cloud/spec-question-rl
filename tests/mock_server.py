"""테스트용 가짜 OpenAI 호환 서버."""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "measure"))
from common import VARIANT_DEFECTS, read_jsonl  # noqa: E402

# 변형별 기대 채점 결과 (1c는 TypeError가 날 수도 있어서 둘 다 허용)
EXPECTED = {
    "prompt": {"passed"},
    "prompt1a": {"passed"},
    "prompt1c": {"wrong_answer", "runtime_error"},
    "prompt1p": {"syntax_error"},
    "prompt2ac": {"timeout"},
    "prompt2ap": {"no_entry_point"},
    "prompt2cp": {"runtime_error"},
    "prompt3acp": {"passed"},
}


def _entry_function(prob: dict) -> str:
    full = prob["original_prompt"] + prob["canonical_solution"]
    for node in ast.parse(full).body:
        if isinstance(node, ast.FunctionDef) and node.name == prob["entry_point"]:
            return ast.get_source_segment(full, node)
    raise ValueError(prob["task_id"])


def _signature(prob: dict) -> str:
    """기준 풀이의 def 줄(여러 줄일 수 있음)에서 인자 목록만 꺼낸다."""
    fn = next(n for n in ast.parse(prob["original_prompt"] + prob["canonical_solution"]).body
              if isinstance(n, ast.FunctionDef) and n.name == prob["entry_point"])
    return ", ".join(a.arg for a in fn.args.args)


def canned_code(prob: dict, variant: str, prompt_text: str) -> str:
    ep, args = prob["entry_point"], _signature(prob)
    good = _entry_function(prob)
    if variant == "prompt":
        return good
    if variant == "prompt1a":
        if "def candidate(" in prompt_text:  # 명세가 candidate라는 이름을 쓰면 모델도 그 이름으로 답한다고 가정
            return re.sub(r"\b%s\b" % re.escape(ep), "candidate", good)
        return good
    if variant == "prompt1c":
        return f"def {ep}({args}):\n    return None\n"
    if variant == "prompt1p":
        return f"def {ep}({args}):\n    return (((\n"
    if variant == "prompt2ac":
        return f"def {ep}({args}):\n    while True:\n        pass\n"
    if variant == "prompt2ap":
        return f"def solve({args}):\n    return None\n"
    if variant == "prompt2cp":
        return f"def {ep}({args}):\n    raise ValueError('boom')\n"
    if variant == "prompt3acp":
        return good + "\n\nprint('module level output')\nif __name__ == '__main__':\n    input()\n"
    raise ValueError(variant)


class Handler(BaseHTTPRequestHandler):
    prompts: dict = {}       # 명세 본문 -> (문제, 명세 종류)
    masked: dict = {}        # 함수 이름을 가린 명세 본문 -> 명세 종류
    seen: set = set()
    lock = threading.Lock()
    counter = 0

    def log_message(self, *args):  # 요청 로그를 끈다
        pass

    def _send(self, status: int, body: dict, headers: dict | None = None) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != "Bearer test-key":
            return self._send(401, {"error": {"message": "bad key", "code": 401}})
        system, user = payload["messages"][0]["content"], payload["messages"][1]["content"]

        # 재시도 테스트: 첫 시도 429, 10번째마다 500
        key = json.dumps(payload, sort_keys=True)
        with Handler.lock:
            Handler.counter += 1
            first_time = key not in Handler.seen
            Handler.seen.add(key)
            n = Handler.counter
        if first_time and zlib.crc32(key.encode()) % 3 == 0:
            return self._send(429, {"error": {"message": "slow down", "code": 429}}, {"Retry-After": "0"})
        if first_time and n % 10 == 0:
            return self._send(500, {"error": {"message": "oops", "code": 500}})

        if "single integer" in system:  # 결함 의심 점수 요청
            body = user.split("```python\n", 1)[1].split("\n```", 1)[0]
            variant = Handler.prompts[body][1] if body in Handler.prompts else Handler.masked[body]
            defect = "a" if "is ambiguous" in user else "c" if "is inconsistent" in user else "p"
            present = defect in VARIANT_DEFECTS[variant]
            score = (75 if present else 25) + (len(body) % 21 - 10)  # 약간의 흔들림
            text = f"{score}"
        else:  # 코드 생성 요청
            prob, variant = Handler.prompts[user]
            text = "Here is the code.\n```python\n" + canned_code(prob, variant, user) + "\n```\n"
        self._send(
            200,
            {
                "id": "mock",
                "model": payload["model"],
                "provider": "Mock",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(system + user) // 4, "completion_tokens": len(text) // 4},
            },
        )


def start(data_path: str, port: int = 0) -> ThreadingHTTPServer:
    for prob in read_jsonl(data_path):
        for variant, text in prob["prompts"].items():
            Handler.prompts[text] = (prob, variant)
            Handler.masked[re.sub(r"\b%s\b" % re.escape(prob["entry_point"]), "candidate", text)] = variant
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    srv = start(sys.argv[1] if len(sys.argv) > 1 else "data/problems.jsonl", 8765)
    print("모의 서버: http://127.0.0.1:8765  (Ctrl+C로 종료)")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        srv.shutdown()
