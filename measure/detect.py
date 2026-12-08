"""명세별 결함 의심 점수(0-100) 측정."""
from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEFECT_TYPES, VARIANT_DEFECTS, iter_prompts, load_env_file, read_jsonl, select_problems  # noqa: E402
from llm_client import (  # noqa: E402
    add_api_args,
    finalize_payload,
    print_estimate,
    provider_field,
    run_for_args,
    validate_api_args,
)

SYSTEM_PROMPT = (
    "You review programming task descriptions before they are implemented. "
    "Answer with a single integer from 0 to 100 and nothing else."
)
QUESTIONS = {
    "a": "is ambiguous, meaning that a statement in it allows more than one reasonable interpretation "
    "of what the function should do",
    "c": "is inconsistent, meaning that its examples contradict its textual description",
    "p": "is incomplete, meaning that information needed to implement the function is missing",
}
USER_TEMPLATE = (
    "Task description:\n```python\n{prompt}\n```\n\n"
    "How likely is it that this description {question}? "
    "0 means certainly not, 100 means certainly yes. Answer with one integer."
)


def mask_name(prompt_text: str, entry_point: str) -> str:
    return re.sub(r"\b%s\b" % re.escape(entry_point), "candidate", prompt_text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/problems.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--mask-name", action="store_true", help="함수 이름을 candidate로 통일한 뒤 묻는다(비교 실험용)")
    ap.add_argument("--max-tokens", type=int, default=8)
    add_api_args(ap)
    args = ap.parse_args()
    validate_api_args(args)
    load_env_file()

    problems = select_problems(read_jsonl(args.data), args.limit, args.sample_seed)
    if not problems:
        raise SystemExit(f"{args.data} 에 문제가 없습니다. 먼저 measure/prepare_data.py 를 실행하세요.")

    jobs = []
    for prob, variant, text in iter_prompts(problems):
        shown = mask_name(text, prob["entry_point"]) if args.mask_name else text
        for defect in DEFECT_TYPES:
            payload = {
                "model": args.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(prompt=shown, question=QUESTIONS[defect])},
                ],
                "temperature": 0,
                "max_tokens": args.max_tokens,
            }
            payload.update(provider_field(args))
            payload = finalize_payload(payload, args)
            jobs.append(
                {
                    "key": {"task_id": prob["task_id"], "variant": variant, "defect": defect},
                    # present = 이 명세에 실제로 그 결함이 들어 있는지(정답 표시)
                    "extra": {"present": defect in VARIANT_DEFECTS[variant], "masked": args.mask_name},
                    "payload": payload,
                }
            )

    print(f"문제 {len(problems)}개, 모델 {args.model}")
    print_estimate(jobs, 2, args)
    if args.dry_run:
        return
    stats = run_for_args(jobs, args, ("task_id", "variant", "defect"))
    if stats["stopped"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
