#!/usr/bin/env python3
"""테스트용 가짜 claude 실행 파일."""
import json
import os
import sys

argv = sys.argv[1:]
prompt = sys.stdin.read()
log = os.environ.get("FAKE_CLAUDE_LOG")
if log:
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "argv": argv,
            "cwd": os.getcwd(),
            "has_anthropic_key": "ANTHROPIC_API_KEY" in os.environ,
            "has_llm_key": "LLM_API_KEY" in os.environ,
            "prompt_len": len(prompt),
        }) + "\n")

mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
if mode == "limit":
    print(json.dumps({"type": "result", "subtype": "error", "is_error": True,
                      "result": "Claude usage limit reached. Your limit will reset at 5pm."}))
    sys.exit(1)
if mode == "flaky":
    marker = os.environ["FAKE_CLAUDE_FLAKY_MARKER"]
    if not os.path.exists(marker):
        open(marker, "w").close()
        print("not json")
        sys.exit(1)

system = argv[argv.index("--system-prompt") + 1]
if "0 to 100" in system or "0-100" in system or "integer" in system.lower():
    text = "42"
else:
    text = "```python\ndef f():\n    return 1\n```"
print(json.dumps({
    "type": "result", "subtype": "success", "is_error": False, "result": text,
    "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 7},
    "modelUsage": {"claude-haiku-5-5": {}}, "total_cost_usd": 0.0001,
}))
