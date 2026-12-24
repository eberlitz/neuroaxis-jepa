#!/usr/bin/env bash
# Anti-stall watchdog wrapper for `rocm-dev` distrobox builds and GPU jobs.
#
# Usage:
#   scripts/run_rocm_job.sh <log_file> <max_idle_secs> <max_total_secs> -- <command...>
#
# Safeguards:
#   1. Disables host `sccache` inside `rocm-dev` (`CARGO_BUILD_RUSTC_WRAPPER='' RUSTC_WRAPPER=''`)
#      and pins `CC=gcc CXX=g++` so `cc-rs` builds `cubecl-llvm` cleanly.
#   2. Redirects stdin from `/dev/null` so `podman exec --interactive` can never hang on EOF.
#   3. Runs the job in its own session/process group (`setsid`) and polls `<log_file>` size/mtime
#      every 10s. If the log stops advancing for `<max_idle_secs>` or wall time exceeds
#      `<max_total_secs>`, kills the entire process group (TERM -> KILL) plus any stray
#      `neuroaxis-cli` process and exits 124.
#   4. Always prints `exit=<RC>` and the last 30 lines of `<log_file>`.

set -uo pipefail

if [[ $# -lt 5 ]]; then
    echo "Usage: $0 <log_file> <max_idle_secs> <max_total_secs> -- <command...>" >&2
    exit 2
fi

LOG_FILE="$1"
MAX_IDLE="$2"
MAX_TOTAL="$3"
shift 3
if [[ "$1" != "--" ]]; then
    echo "Expected '--' separator before command, got '$1'" >&2
    exit 2
fi
shift

if [[ $# -eq 0 ]]; then
    echo "Missing command after '--'" >&2
    exit 2
fi

CMD_STR="$(printf '%q ' "$@")"
mkdir -p "$(dirname "${LOG_FILE}")"
: > "${LOG_FILE}"

# Launch in a new session so `kill -TERM -$PGID` tears down the whole tree.
setsid distrobox enter rocm-dev -- bash -lc \
    "export CARGO_BUILD_RUSTC_WRAPPER='' RUSTC_WRAPPER='' CC=gcc CXX=g++; exec ${CMD_STR}" \
    < /dev/null >> "${LOG_FILE}" 2>&1 &
JOB_PID=$!

START_TS="$(date +%s)"
LAST_CHANGE_TS="${START_TS}"
LAST_SIZE=0

kill_job() {
    local reason="$1"
    echo "[watchdog] ${reason}; terminating PID=${JOB_PID} process group" >> "${LOG_FILE}"
    kill -TERM -- "-${JOB_PID}" 2>/dev/null || kill -TERM "${JOB_PID}" 2>/dev/null || true
    pkill -TERM -x neuroaxis-cli 2>/dev/null || true
    sleep 5
    kill -KILL -- "-${JOB_PID}" 2>/dev/null || kill -KILL "${JOB_PID}" 2>/dev/null || true
    pkill -KILL -x neuroaxis-cli 2>/dev/null || true
}

RC=0
TIMED_OUT=0
while kill -0 "${JOB_PID}" 2>/dev/null; do
    sleep 10
    kill -0 "${JOB_PID}" 2>/dev/null || break

    NOW_TS="$(date +%s)"
    CUR_SIZE="$(stat -c%s "${LOG_FILE}" 2>/dev/null || echo 0)"
    if [[ "${CUR_SIZE}" != "${LAST_SIZE}" ]]; then
        LAST_SIZE="${CUR_SIZE}"
        LAST_CHANGE_TS="${NOW_TS}"
    fi

    IDLE_SECS=$((NOW_TS - LAST_CHANGE_TS))
    TOTAL_SECS=$((NOW_TS - START_TS))
    if [[ "${IDLE_SECS}" -ge "${MAX_IDLE}" ]]; then
        kill_job "STALL detected (no log output for ${IDLE_SECS}s, limit ${MAX_IDLE}s)"
        TIMED_OUT=1
        break
    fi
    if [[ "${TOTAL_SECS}" -ge "${MAX_TOTAL}" ]]; then
        kill_job "TIMEOUT reached (${TOTAL_SECS}s >= ${MAX_TOTAL}s)"
        TIMED_OUT=1
        break
    fi
done

wait "${JOB_PID}" 2>/dev/null
WAIT_RC=$?
if [[ "${TIMED_OUT}" -eq 1 ]]; then
    RC=124
else
    RC="${WAIT_RC}"
fi

echo "exit=${RC}"
tail -n 30 "${LOG_FILE}"
exit "${RC}"
