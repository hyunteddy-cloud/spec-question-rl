"""Claude 구독으로 `claude -p` 호출 (Haiku, Sonnet 측정용).

temperature, max_tokens는 지정할 수 없음. ANTHROPIC_API_KEY는 호출할 때 환경에서 뺀다.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile

# 재시도해도 안 풀리는 오류 (한도, 로그인 등)
_STOP_HINTS = ("limit", "usage", "quota", "log in", "login", "authenticat", "credit", "billing", "not found", "invalid")


class CliError(Exception):
    def __init__(self, message: str, fatal: bool):
        super().__init__(message)
        self.fatal = fatal


def _env() -> dict:
    env = dict(os.environ)
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LLM_API_KEY", "OPENROUTER_API_KEY"):
        env.pop(k, None)  # 구독 대신 API 요금이 나가지 않도록
    return env


def call_once(payload: dict, claude_bin: str, timeout: float) -> dict:
    """claude -p 한 번. 결과를 OpenAI 응답과 같은 모양으로 돌려준다."""
    system = next(m["content"] for m in payload["messages"] if m["role"] == "system")
    user = next(m["content"] for m in payload["messages"] if m["role"] == "user")
    cmd = [
        claude_bin, "-p",
        "--model", payload["model"],
        "--system-prompt", system,          # 기본 시스템 프롬프트 대체
        "--tools", "",                      # 도구 전부 끔
        "--safe-mode",                      # CLAUDE.md, 메모리, 훅, 플러그인 끔
        "--strict-mcp-config",              # MCP 없음
        "--max-turns", "1",
        "--no-session-persistence",
        "--output-format", "json",
    ]
    if payload.get("effort"):
        cmd += ["--effort", payload["effort"]]
    with tempfile.TemporaryDirectory(prefix="clarify_claude_") as cwd:  # 프로젝트 설정이 없는 빈 폴더
        try:
            proc = subprocess.run(
                cmd, input=user, capture_output=True, text=True, encoding="utf-8",
                cwd=cwd, env=_env(), timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise CliError("claude -p 시간 초과", fatal=False) from None
        except FileNotFoundError:
            raise CliError(f"{claude_bin} 를 찾을 수 없습니다. Claude Code를 설치하세요.", fatal=True) from None

    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        msg = (proc.stderr or proc.stdout).strip()[:500]
        fatal = proc.returncode != 0 and any(h in msg.lower() for h in _STOP_HINTS)
        raise CliError(f"claude -p 출력이 JSON이 아닙니다(종료 코드 {proc.returncode}): {msg}", fatal) from None
    if out.get("is_error") or proc.returncode != 0:
        msg = str(out.get("result") or out.get("subtype") or proc.stderr)[:500]
        fatal = any(h in msg.lower() for h in _STOP_HINTS)
        raise CliError(f"claude -p 오류: {msg}", fatal)

    usage = out.get("usage") or {}
    tokens_in = sum(int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    model_usage = out.get("modelUsage") or {}
    return {
        "model": ",".join(model_usage) or payload["model"],
        "provider": "claude-subscription",
        "choices": [{"message": {"content": out.get("result") or ""}, "finish_reason": out.get("subtype")}],
        "usage": {"prompt_tokens": tokens_in, "completion_tokens": int(usage.get("output_tokens") or 0)},
        "cost_usd_equiv": out.get("total_cost_usd"),  # API로 냈다면의 추정값. 구독에서는 청구되지 않는다
    }


def make_caller(claude_bin: str = "claude", timeout: float = 300.0, max_retries: int = 2):
    """llm_client.run_jobs 에 넘길 호출 함수. 일시적 오류만 몇 번 다시 시도한다."""
    from llm_client import ApiError  # 순환 import를 피하려고 여기서 불러온다

    # 임시 폴더에서 실행하므로 절대 경로로
    resolved = shutil.which(claude_bin)
    if resolved is None:
        raise SystemExit(f"{claude_bin} 를 찾을 수 없습니다. Claude Code를 설치하고 `claude` 로 구독 계정에 로그인하세요.")
    claude_bin = os.path.abspath(resolved)

    def caller(payload: dict, stop) -> dict:
        for attempt in range(max_retries + 1):
            if stop is not None and stop.is_set():
                raise RuntimeError("중단됨")
            try:
                return call_once(payload, claude_bin, timeout)
            except CliError as e:
                if e.fatal or attempt == max_retries:
                    # 한도 등: 전체 중단, 나중에 같은 명령으로 이어서 한다
                    raise ApiError(0, str(e)) from None
        raise RuntimeError("도달할 수 없는 지점")

    return caller
