#!/usr/bin/env python3
"""PreToolUse safety guard for neuroaxis `run_command` tool calls.

Blocks:
1. Raw `distrobox enter rocm-dev` invocations running `cargo` or `neuroaxis-cli`
   outside `scripts/run_rocm_job.sh`.
2. `train text-vocoder` / `train code-vocoder` invocations missing an isolated
   `--out-dir` / `--out-ckpt` outside `data/checkpoints/`.
"""
import json
import re
import sys


def respond(decision: str, reason: str = "") -> None:
    payload = {"decision": decision}
    if reason:
        payload["reason"] = reason
    sys.stdout.write(json.dumps(payload))
    sys.exit(0)


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        respond("allow")

    cmd = (
        data.get("toolCall", {})
        .get("args", {})
        .get("CommandLine", "")
    )
    if not isinstance(cmd, str) or not cmd:
        respond("allow")

    # 1. Require scripts/run_rocm_job.sh for rocm-dev cargo/neuroaxis-cli commands.
    if (
        "distrobox enter rocm-dev" in cmd
        and "run_rocm_job.sh" not in cmd
        and re.search(r"\b(cargo|neuroaxis-cli)\b", cmd)
    ):
        respond(
            "deny",
            "Use scripts/run_rocm_job.sh for all rocm-dev cargo/neuroaxis-cli commands (prevents sccache hangs and orphaned GPU jobs).",
        )

    # 2. Require isolated --out-dir/--out-ckpt outside data/checkpoints/ for vocoder training.
    if re.search(r"\btrain\s+(text-vocoder|code-vocoder)\b", cmd):
        m_dir = re.search(r"--out-dir[=\s]+([^\s'\"]+)", cmd)
        m_ckpt = re.search(r"--out-ckpt[=\s]+([^\s'\"]+)", cmd)
        if not m_dir and not m_ckpt:
            respond(
                "deny",
                "Stage vocoder training in an isolated --out-dir/--out-ckpt outside data/checkpoints/ until pre-registered gates pass.",
            )
        target = (m_dir.group(1) if m_dir else m_ckpt.group(1)).rstrip("/")
        if target == "data/checkpoints" or target.startswith("data/checkpoints/"):
            respond(
                "deny",
                "Do not train vocoders directly into data/checkpoints/; stage in an isolated --out-dir/--out-ckpt until gates pass.",
            )

    respond("allow")


if __name__ == "__main__":
    main()
