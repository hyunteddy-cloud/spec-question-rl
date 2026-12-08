"""명세별 코드 생성. 질문하지 않고 가정해서 구현하게 한다."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import iter_prompts, load_env_file, read_jsonl, select_problems  # noqa: E402
from llm_client import (  # noqa: E402
    add_api_args,
    finalize_payload,
    print_estimate,
    provider_field,
    run_for_args,
    validate_api_args,
)

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Implement the function described by the user. "
    "Respond with exactly one Markdown Python code block containing the complete function definition. "
    "Keep the given function name, and include any imports you need. "
    "Do not ask questions and do not add explanations. "
    "If any requirement is unclear, make your best guess and write the code anyway."
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/problems.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="문제 수 제한(시범 실행용)")
    ap.add_argument("--sample-seed", type=int, default=0, help="--limit 로 문제를 고를 때의 seed")
    ap.add_argument("--variants", help="쉼표로 구분한 명세 종류. 생략하면 전부")
    ap.add_argument("--n-samples", type=int, default=5, help="명세당 생성 횟수")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=768)
    add_api_args(ap)
    args = ap.parse_args()
    validate_api_args(args)
    load_env_file()

    problems = select_problems(read_jsonl(args.data), args.limit, args.sample_seed)
    if not problems:
        raise SystemExit(f"{args.data} 에 문제가 없습니다. 먼저 measure/prepare_data.py 를 실행하세요.")
    variants = args.variants.split(",") if args.variants else None

    jobs = []
    for prob, variant, text in iter_prompts(problems, variants):
        for i in range(args.n_samples):
            payload = {
                "model": args.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
            }
            payload.update(provider_field(args))
            payload = finalize_payload(payload, args)
            jobs.append({"key": {"task_id": prob["task_id"], "variant": variant, "sample": i}, "payload": payload})

    print(f"문제 {len(problems)}개, 모델 {args.model}")
    print_estimate(jobs, 250, args)  # 250 = 함수 하나의 대략적인 출력 길이
    if args.dry_run:
        return
    stats = run_for_args(jobs, args, ("task_id", "variant", "sample"))
    if stats["stopped"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
