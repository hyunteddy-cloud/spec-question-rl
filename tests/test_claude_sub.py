"""구독 백엔드(--backend claude-sub) 테스트."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAKE = str(ROOT / "tests" / "fake_claude.py")


def run(script, *args, env=None):
    return subprocess.run([sys.executable, str(ROOT / "measure" / script), *args], env=env, capture_output=True, text=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/problems.jsonl")
    data = ap.parse_args().data
    with tempfile.TemporaryDirectory() as tmp:
        log = os.path.join(tmp, "log.jsonl")
        env = dict(os.environ, FAKE_CLAUDE_LOG=log, ANTHROPIC_API_KEY="sk-must-not-leak", LLM_API_KEY="x")
        common = ["--data", data, "--limit", "3", "--model", "haiku", "--backend", "claude-sub", "--claude-bin", FAKE]

        gen = os.path.join(tmp, "gen.jsonl")
        r = run("generate.py", *common, "--variants", "prompt", "--n-samples", "2", "--effort", "low", "--out", gen, env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        recs = [json.loads(x) for x in open(gen, encoding="utf-8")]
        assert len(recs) == 6 and all(x["provider"] == "claude-subscription" for x in recs)
        assert "temperature" not in recs[0]["params"] and recs[0]["params"]["effort"] == "low"

        det = os.path.join(tmp, "det.jsonl")
        r = run("detect.py", *common, "--out", det, env=env)
        assert r.returncode == 0, r.stdout + r.stderr
        assert {json.loads(x)["text"] for x in open(det, encoding="utf-8")} == {"42"}

        calls = [json.loads(x) for x in open(log, encoding="utf-8")]
        assert not any(c["has_anthropic_key"] or c["has_llm_key"] for c in calls), "키가 claude -p 로 넘어갔습니다"
        argv = calls[0]["argv"]
        assert argv[argv.index("--tools") + 1] == "" and "--system-prompt" in argv and "--strict-mcp-config" in argv and "--safe-mode" in argv
        assert all(os.path.basename(c["cwd"]).startswith("clarify_claude_") for c in calls)

        r = run("generate.py", *common, "--variants", "prompt", "--n-samples", "2", "--out", gen, env=env)
        assert "남은 호출 0건" in r.stdout, "이어하기가 동작하지 않습니다"

        lim = os.path.join(tmp, "lim.jsonl")
        n_before = len(open(log, encoding="utf-8").readlines())
        r = run("generate.py", *common, "--variants", "prompt", "--n-samples", "1", "--workers", "1", "--out", lim,
                env=dict(env, FAKE_CLAUDE_MODE="limit"))
        assert r.returncode == 2 and "usage limit" in r.stdout, r.stdout
        assert len(open(log, encoding="utf-8").readlines()) - n_before == 1, "한도 오류 뒤에도 계속 호출했습니다"

        r = run("generate.py", *common, "--provider", "cloudflare", "--out", lim, env=env)
        assert r.returncode != 0
    print("구독 백엔드 점검을 통과했습니다.")


if __name__ == "__main__":
    main()
