---
trigger: always_on
---

# Session Boundaries, Handover & GPU Pre-Flight Hygiene

## 1. When to Recommend a Fresh Conversation
Proactively tell the user to start a fresh chat — with a ready-to-paste handover prompt — as soon as any of the following occurs **and** no background build or GPU job is still running:
1. **Phase or milestone completed:** Immediately after committing a completed phase/milestone and updating `docs/JOURNAL.md`, `docs/PLAN_*.md`, or `ROADMAP.md`.
2. **Post-compaction clean checkpoint:** Context compaction has already occurred (`<CONTEXT_SUMMARY>` present) and the current sub-task just reached a clean stopping point.
3. **Track pivot or debugging reset:** Switching to an unrelated subsystem/milestone, or after a long debugging thread with multiple failed/reverted attempts.

## 2. Handover Format
Before recommending a fresh chat:
1. Persist all durable state (plan scorecard, benchmark numbers, checkpoint paths/SHA-256s, and open pitfalls) to disk (`docs/PLAN_*.md`, `docs/JOURNAL.md`, or a short `docs/HANDOVER_*.md` if mid-phase) so nothing depends on chat memory.
2. State explicitly: **"Good point to start a fresh chat"** with a one-sentence reason.
3. End with a single copy-pasteable prompt inside a fenced code block containing **durable file pointers** (never prose summaries of config numbers):
   - Current branch/HEAD and exact files to read first (`docs/PLAN_*.md`, latest `docs/JOURNAL.md` entry, relevant `.meta.json`s)
   - Exact next phase/milestone/ticket and scope
   - Any staged checkpoint dirs, Drive/Colab paths, or untouched baselines to preserve
   - Reminder to re-index `codebase-memory-mcp` if stale and follow the pre-flight checklist below

## 3. GPU & Config Pre-Flight Hygiene
- **Verify before assuming:** Never guess build profile behavior, batch/VRAM limits, or config defaults from memory; inspect the exact file (`Cargo.toml`, `<ckpt>.meta.json`, `*Config::default()`) first.
- **Warm-start & multi-minute GPU pre-flight:** Before any `> 5 min` GPU run, print `<ckpt>.meta.json` vs CLI/default config (`block_size`, `profile`, `vocab_size`, `cond_dim`), and on any new GPU/batch shape check 1 chunk's speed and VRAM (`nvidia-smi` / DRM) before committing to a long run.
- **`rocm-dev` wrapper:** Run every `rocm-dev` build, train, or bench command through `scripts/run_rocm_job.sh` (never bare `distrobox enter rocm-dev` with host `sccache`).
- **Raw sample inspection:** On every text/code model gate, inspect representative raw generated outputs alongside aggregate metrics before promoting.
