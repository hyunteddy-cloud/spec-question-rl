"""OpenAI 호환 API 호출 (재시도, 이어하기, 예산 제한)."""
from __future__ import annotations

import http.client
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import JsonlWriter, read_jsonl  # noqa: E402

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
# 잠시 뒤 다시 시도하면 풀릴 수 있는 상태 코드
RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529}


class ApiError(Exception):
    def __init__(self, status: int, body: str, retry_after: float | None = None):
        super().__init__(f"HTTP {status}: {body[:300]}" if status else body[:500])
        self.status = status
        self.body = body
        self.retry_after = retry_after


def post_chat(base_url: str, api_key: str, payload: dict, timeout: float = 120.0) -> dict:
    """요청 한 번. 실패하면 ApiError(HTTP 오류) 또는 OSError(연결 문제)를 낸다."""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        retry_after = None
        try:
            retry_after = float(e.headers.get("Retry-After", ""))
        except (TypeError, ValueError):
            pass
        raise ApiError(e.code, body, retry_after) from None
    # 일부 서비스는 HTTP 200으로 오류 본문을 돌려준다.
    if "choices" not in data or not data["choices"]:
        err = data.get("error") or {}
        code = err.get("code")
        raise ApiError(code if isinstance(code, int) else 502, json.dumps(data)[:500])
    return data


def call_with_retries(base_url, api_key, payload, max_retries=6, timeout=120.0, stop=None) -> dict:
    for attempt in range(max_retries + 1):
        if stop is not None and stop.is_set():
            raise RuntimeError("중단됨")
        try:
            return post_chat(base_url, api_key, payload, timeout)
        except ApiError as e:
            if e.status not in RETRYABLE or attempt == max_retries:
                raise
            wait = e.retry_after if e.retry_after is not None else min(60.0, 2.0**attempt)
        except (OSError, http.client.HTTPException, json.JSONDecodeError):  # 시간 초과, 연결 끊김, 깨진 응답
            if attempt == max_retries:
                raise
            wait = min(60.0, 2.0**attempt)
        time.sleep(wait + random.uniform(0, 0.5))
    raise RuntimeError("도달할 수 없는 지점")


def run_jobs(
    jobs: list[dict],
    out_path: str,
    model: str,
    base_url: str,
    api_key: str,
    key_fields: tuple,
    workers: int = 4,
    price_in: float | None = None,
    price_out: float | None = None,
    max_usd: float | None = None,
    max_retries: int = 6,
    timeout: float = 120.0,
    caller=None,
) -> dict:
    """jobs를 동시에 호출해 결과를 out_path에 한 줄씩 덧붙인다."""
    if caller is None:
        def caller(payload, stop):
            return call_with_retries(base_url, api_key, payload, max_retries, timeout, stop)

    done = set()
    for rec in read_jsonl(out_path):
        if rec.get("model") != model:
            raise SystemExit(
                f"{out_path} 에 다른 모델({rec.get('model')})의 결과가 있습니다. 모델마다 출력 파일을 따로 두세요."
            )
        done.add(tuple(rec[k] for k in key_fields))
    todo = [j for j in jobs if tuple(j["key"][k] for k in key_fields) not in done]
    print(f"전체 {len(jobs)}건 중 {len(jobs) - len(todo)}건은 이미 있어 건너뜁니다. 남은 호출 {len(todo)}건.")
    if not todo:
        return {"called": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "stopped": None}

    writer = JsonlWriter(out_path)
    lock = threading.Lock()
    stop = threading.Event()
    stats = {"called": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "stopped": None}

    def work(job: dict) -> None:
        if stop.is_set():
            return
        started = time.time()
        try:
            data = caller(job["payload"], stop)
        except RuntimeError:
            return
        except ApiError as e:
            with lock:
                if not stop.is_set():
                    stats["stopped"] = f"API 오류로 중단: {e}"
                    stop.set()
            return
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as e:
            with lock:
                if not stop.is_set():
                    stats["stopped"] = f"연결 문제로 중단: {type(e).__name__}: {e}"
                    stop.set()
            return

        choice = data["choices"][0]
        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens") or 0)
        tokens_out = int(usage.get("completion_tokens") or 0)
        record = dict(job["key"])
        record.update(job.get("extra", {}))
        record.update(
            {
                "model": model,
                "response_model": data.get("model"),
                "provider": data.get("provider"),
                "text": (choice.get("message") or {}).get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "latency_s": round(time.time() - started, 3),
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "params": {k: v for k, v in job["payload"].items() if k != "messages"},
            }
        )
        if data.get("cost_usd_equiv") is not None:
            record["cost_usd_equiv"] = data["cost_usd_equiv"]
        writer.write(record)
        with lock:
            stats["called"] += 1
            stats["tokens_in"] += tokens_in
            stats["tokens_out"] += tokens_out
            if price_in is not None and price_out is not None:
                stats["usd"] = (stats["tokens_in"] * price_in + stats["tokens_out"] * price_out) / 1e6
                if max_usd is not None and stats["usd"] >= max_usd and not stop.is_set():
                    stats["stopped"] = f"예산 한도 ${max_usd} 에 도달해 중단"
                    stop.set()
            if stats["called"] % 50 == 0:
                print(f"  {stats['called']}/{len(todo)}건 완료, 누적 약 ${stats['usd']:.3f}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(work, j) for j in todo]
        for fut in as_completed(futures):
            fut.result()
    writer.close()

    print(
        f"호출 {stats['called']}건, 입력 {stats['tokens_in']:,} 토큰, 출력 {stats['tokens_out']:,} 토큰, "
        f"추정 비용 ${stats['usd']:.3f}"
    )
    if stats["stopped"]:
        print("!!", stats["stopped"])
        print("   같은 명령을 다시 실행하면 남은 부분부터 이어서 진행합니다.")
    return stats


def add_api_args(ap) -> None:
    """generate.py와 detect.py가 함께 쓰는 명령줄 옵션."""
    ap.add_argument("--model", required=True, help="예: qwen/qwen-2.5-coder-32b-instruct, 구독이면 haiku 또는 sonnet")
    ap.add_argument(
        "--backend", choices=["api", "claude-sub"], default="api",
        help="api: OpenAI 호환 HTTP API(기본). claude-sub: Claude 구독으로 claude -p 호출",
    )
    ap.add_argument("--effort", help="claude-sub 전용. 추론 노력(low, medium, high 등). 모든 호출에 같은 값")
    ap.add_argument("--claude-bin", default="claude", help="claude-sub 전용. claude 실행 파일 경로")
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL))
    ap.add_argument("--provider", help="OpenRouter 전용. 이 업체만 쓰고 다른 업체로 넘어가지 않게 한다(예: cloudflare)")
    ap.add_argument("--workers", type=int, default=4, help="동시 요청 수")
    ap.add_argument("--price-in", type=float, help="입력 100만 토큰당 달러")
    ap.add_argument("--price-out", type=float, help="출력 100만 토큰당 달러")
    ap.add_argument("--max-usd", type=float, help="누적 추정 비용이 이 값을 넘으면 중단")
    ap.add_argument("--dry-run", action="store_true", help="호출하지 않고 건수와 예상 비용만 출력")


def validate_api_args(args) -> None:
    if args.backend == "claude-sub" and args.provider:
        raise SystemExit("--provider 는 OpenRouter 전용입니다. --backend claude-sub 와 함께 쓸 수 없습니다.")
    if args.backend == "claude-sub":
        print("알림: 구독 호출(claude -p)은 temperature와 max_tokens를 정할 수 없어 모델 기본값으로 생성합니다.")
        if args.price_in is None:
            print("      구독 사용량은 돈으로 청구되지 않습니다. 기록의 cost_usd_equiv 는 API였다면의 추정값입니다.")
    if (args.price_in is None) != (args.price_out is None):
        raise SystemExit("--price-in 과 --price-out 은 함께 줘야 합니다.")
    if args.max_usd is not None and args.price_in is None:
        raise SystemExit("--max-usd 를 쓰려면 --price-in 과 --price-out 도 줘야 합니다(비용을 계산할 단가가 필요합니다).")


def get_api_key() -> str:
    key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("API 키가 없습니다. .env 파일이나 환경 변수에 LLM_API_KEY 를 넣으세요.")
    return key


def finalize_payload(payload: dict, args) -> dict:
    """구독 호출이면 temperature, max_tokens 제거 (지정 불가)."""
    if args.backend == "claude-sub":
        payload = {k: v for k, v in payload.items() if k not in ("temperature", "max_tokens", "provider")}
        payload["backend"] = "claude-sub"
        if args.effort:
            payload["effort"] = args.effort
    return payload


def run_for_args(jobs: list[dict], args, key_fields: tuple) -> dict:
    """명령줄 옵션에 맞는 백엔드로 run_jobs 를 부른다."""
    if args.backend == "claude-sub":
        from claude_cli import make_caller

        caller, api_key = make_caller(args.claude_bin), None
    else:
        caller, api_key = None, get_api_key()
    return run_jobs(
        jobs, args.out, args.model, args.base_url, api_key, key_fields=key_fields,
        workers=args.workers, price_in=args.price_in, price_out=args.price_out, max_usd=args.max_usd, caller=caller,
    )


def provider_field(args) -> dict:
    if not args.provider:
        return {}
    return {"provider": {"order": [p.strip() for p in args.provider.split(",")], "allow_fallbacks": False}}


def print_estimate(jobs: list[dict], out_tokens_each: int, args) -> None:
    """호출 전에 건수와 대략의 비용을 보여준다. 토큰 수는 글자 수/4로 어림한 값이다."""
    chars = sum(len(m["content"]) for j in jobs for m in j["payload"]["messages"])
    tokens_in = chars // 4
    tokens_out = out_tokens_each * len(jobs)
    msg = f"호출 {len(jobs)}건, 입력 약 {tokens_in:,} 토큰, 출력 약 {tokens_out:,} 토큰(어림값)"
    if args.price_in is not None and args.price_out is not None:
        usd = (tokens_in * args.price_in + tokens_out * args.price_out) / 1e6
        msg += f", 예상 비용 약 ${usd:.2f}"
    print(msg)
