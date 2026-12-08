"""HumanEvalComm 명세 + HumanEval 테스트 -> data/problems.jsonl

    python measure/prepare_data.py --source github
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import VARIANTS  # noqa: E402

HF_ROWS = "https://datasets-server.huggingface.co/rows"
GH_RAW = "https://raw.githubusercontent.com/jie-jw-wu/human-eval-comm/main/Benchmark/"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "clarify-rl-measure"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def fetch_hf(dataset: str, config: str, split: str, sources: list) -> list[dict]:
    """HF datasets-server rows API로 전체 행 받기 (페이지당 100행)."""
    rows, offset = [], 0
    while True:
        query = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": 100}
        )
        raw = _get(f"{HF_ROWS}?{query}")
        sources.append({"url": f"{HF_ROWS}?{query}", "sha256": hashlib.sha256(raw).hexdigest()})
        page = json.loads(raw)
        for item in page["rows"]:
            if item.get("truncated_cells"):
                raise SystemExit(f"잘린 셀이 있습니다: {dataset} 행 {item['row_idx']}. --source github 로 다시 시도하세요.")
            rows.append(item["row"])
        offset += len(page["rows"])
        if not page["rows"] or offset >= page["num_rows_total"]:
            return rows


def fetch_jsonl(url_or_path: str, sources: list) -> list[dict]:
    if url_or_path.startswith("http"):
        raw = _get(url_or_path)
    else:
        with open(url_or_path, "rb") as f:
            raw = f.read()
    sources.append({"url": url_or_path, "sha256": hashlib.sha256(raw).hexdigest()})
    return [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["hf", "github", "github-v2"], default="hf")
    ap.add_argument("--comm-file", help="이미 받은 HumanEvalComm JSONL 경로")
    ap.add_argument("--humaneval-file", help="이미 받은 HumanEval JSONL 경로")
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    sources: list[dict] = []
    if args.comm_file or args.humaneval_file:
        if not (args.comm_file and args.humaneval_file):
            raise SystemExit("--comm-file 과 --humaneval-file 은 함께 줘야 합니다.")
        comm = fetch_jsonl(args.comm_file, sources)
        heval = fetch_jsonl(args.humaneval_file, sources)
        source = "files"
    elif args.source == "hf":
        comm = fetch_hf("jie-jw-wu/HumanEvalComm", "default", "train", sources)
        heval = fetch_hf("openai/openai_humaneval", "openai_humaneval", "test", sources)
        source = "hf"
    else:
        name = "HumanEvalComm_v2.jsonl" if args.source == "github-v2" else "HumanEvalComm.jsonl"
        comm = fetch_jsonl(GH_RAW + name, sources)
        heval = fetch_jsonl(GH_RAW + "HumanEval.jsonl", sources)
        source = args.source

    # task_id 기준으로 병합 (열 이름이 name인 경우도 있음)
    heval_by_id = {r["task_id"]: r for r in heval}
    problems, mismatched, missing = [], [], []
    variant_counts = {v: 0 for v in VARIANTS}
    for row in comm:
        task_id = row.get("name") or row.get("task_id")
        base = heval_by_id.get(task_id)
        if base is None:
            missing.append(task_id)
            continue
        prompts = {}
        for v in VARIANTS:
            text = row.get(v)
            if isinstance(text, str) and text.strip():
                prompts[v] = text
                variant_counts[v] += 1
        if "prompt" not in prompts:
            prompts["prompt"] = base["prompt"]
            variant_counts["prompt"] += 1
        if prompts["prompt"].strip() != base["prompt"].strip():
            mismatched.append(task_id)
        problems.append(
            {
                "task_id": task_id,
                "entry_point": base["entry_point"],
                "prompts": prompts,
                "test": base["test"],
                "canonical_solution": base["canonical_solution"],
                "original_prompt": base["prompt"],
            }
        )
    problems.sort(key=lambda p: int(p["task_id"].split("/")[1]))

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "problems.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    manifest = {
        "source": source,
        "files": sources,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_problems": len(problems),
        "variant_counts": variant_counts,
        "n_prompts_total": sum(variant_counts.values()),
        "original_prompt_differs_from_humaneval": mismatched,
        "not_found_in_humaneval": missing,
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"문제 {len(problems)}개를 {out_path} 에 저장했습니다.")
    print("명세 수:", ", ".join(f"{v}={n}" for v, n in variant_counts.items()), f"(합계 {sum(variant_counts.values())})")
    if mismatched:
        print(f"주의: 원본 명세가 HumanEval과 다른 문제 {len(mismatched)}개 (manifest.json 참고)")
    if missing:
        print(f"주의: HumanEval에서 찾지 못한 문제 {len(missing)}개 (manifest.json 참고)")


if __name__ == "__main__":
    main()
