#!/usr/bin/env bash
set -Eeuo pipefail
M2_EVAL=/media/fulei/fuleivla/ecm_vla/runs/robomme_physttt_m2_20261129/eval
source "$M2_EVAL/eval_env.sh"
check_only=0
if [[ ${1:-} == --check-only ]]; then check_only=1; shift; fi
run=${1:?Expected m2_ours or m2_nogate}
case "$run" in
    m2_ours) train_pid=40364; mode=physttt; expected_host=aibox-rf1f0dc38610-7b97bf558-599tt ;;
    m2_nogate) train_pid=194920; mode=nogate; expected_host=aibox-r3ff5ba07a3a-6c9784cd99-crzk8 ;;
    *) exit 2 ;;
esac
[[ $(hostname) == "$expected_host" ]] || { echo "ERROR wrong host for $run"; exit 2; }
checkpoint="$M2_ROOT/runs/$run/checkpoints/20000"
port=28671

training_exited() {
    [[ ! -e "/proc/$train_pid" ]]
}
checkpoint_committed() {
    [[ -d "$checkpoint/params" && -s "$checkpoint/params/_METADATA" &&
       -s "$checkpoint/params/manifest.ocdbt" && -s "$checkpoint/_CHECKPOINT_METADATA" ]] &&
    grep -Eq '"commit_timestamp_nsecs"[[:space:]]*:[[:space:]]*[1-9][0-9]*' "$checkpoint/_CHECKPOINT_METADATA" &&
    grep -Eq '"step"[[:space:]]*:[[:space:]]*20000([,}[:space:]]|$)' "$M2_ROOT/runs/$run/checkpoint.json" &&
    grep -Fq "$checkpoint" "$M2_ROOT/runs/$run/checkpoint.json" &&
    grep -Eq '"step"[[:space:]]*:[[:space:]]*20000([,}[:space:]]|$)' "$M2_ROOT/runs/$run/latest.json"
}
gpu_idle() {
    local usage
    usage=$(nvidia-smi -i 0,1 --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
    awk 'BEGIN { ok=1; count=0 } /^[[:space:]]*[0-9]+[[:space:]]*$/ { count++; if ($1>=500) ok=0; next }
         { ok=0 } END { exit !(ok && count==2) }' <<< "$usage"
}
ready() {
    training_exited && checkpoint_committed && gpu_idle
}
if (( check_only )); then
    if ready; then echo "READY"; exit 0; else echo "WAITING: requires PID exit + committed 20000 + GPU0/1 <500MiB"; exit 3; fi
fi

mkdir -p "$M2_EVAL/queue"
exec 9>"$M2_EVAL/queue/$run.lock"
flock -n 9 || { echo "ERROR queue already active: $run"; exit 2; }
# Children close descriptor 9; only this supervisor owns the queue lock.
test_report="$M2_EVAL/tests/$(hostname).json"
grep -Eq '"all_passed":[[:space:]]*true' "$test_report"
(cd "$M2_EVAL" && sha256sum --status -c "tests/$(hostname).sha256")
echo "$$" > "$M2_EVAL/queue/$run.pid"
echo "WAITING" > "$M2_EVAL/queue/$run.status"
echo "$(date -Is) WAIT_START run=$run pid=$$ ppid=$PPID train_pid=$train_pid max_wait=10800s"
policy_pid=""
suite_pid=""
state=WAITING
stop_owned_group() {
    local pid=${1:-}
    [[ -n "$pid" ]] || return 0
    if kill -0 "$pid" 2>/dev/null; then
        kill -TERM -- "-$pid" 2>/dev/null || true
        for ((i=0;i<30;i++)); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$pid" 2>/dev/null; then kill -KILL -- "-$pid" 2>/dev/null || true; fi
    fi
    wait "$pid" 2>/dev/null || true
}
cleanup() {
    local code=$?
    trap - EXIT INT TERM
    stop_owned_group "$suite_pid"
    stop_owned_group "$policy_pid"
    [[ $code == 0 && $state == DONE ]] || state="FAILED_$state"
    echo "$state" > "$M2_EVAL/queue/$run.status"
    echo "$(date -Is) QUEUE_END state=$state exit=$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
deadline=$((SECONDS+10800))
while ! ready; do
    if (( SECONDS >= deadline )); then echo "ERROR readiness timeout after 3h"; exit 1; fi
    echo "$(date -Is) WAIT: no policy or simulator started"
    sleep 60
done
(cd "$M2_EVAL" && sha256sum --status -c "tests/$(hostname).sha256")
# Recheck immediately before the only GPU-allocating launch.
ready || { echo "ERROR readiness changed"; exit 1; }
state=STARTING_POLICY
echo "$state" > "$M2_EVAL/queue/$run.status"
echo "$(date -Is) READY checkpoint=$checkpoint GPU0=policy GPU1=simulator"
setsid env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda \
    "$M2_POLICY_PY" -B -u "$M2_EVAL/serve_robomme_physttt.py" \
    --checkpoint "$checkpoint" --mode "$mode" --port "$port" 9>&- &
policy_pid=$!
echo "$policy_pid" > "$M2_EVAL/queue/$run.policy.pid"
deadline=$((SECONDS+900))
until curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; do
    kill -0 "$policy_pid" 2>/dev/null || { echo "ERROR policy exited during load"; exit 1; }
    (( SECONDS < deadline )) || { echo "ERROR policy readiness timeout"; exit 1; }
    sleep 2
done
kill -0 "$policy_pid"
run_condition() {
    local label=$1
    shift
    state="$label"
    echo "$state" > "$M2_EVAL/queue/$run.status"
    echo "$(date -Is) START $label"
    setsid env CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cpu \
        PYTHONPATH="$M2_EVAL:$M2_POLICY/examples/robomme:$M2_POLICY/packages/openpi-client/src:$M2_SIM/src" \
        "$M2_SIM_PY" -B -u "$M2_EVAL/eval_robomme_suite.py" \
        --run "$run" --port "$port" --output "$M2_EVAL/results/$run/$label" "$@" 9>&- &
    suite_pid=$!
    echo "$suite_pid" > "$M2_EVAL/queue/$run.suite.pid"
    wait "$suite_pid"
    suite_pid=""
    echo "$(date -Is) COMPLETE $label"
}
run_condition smoke --smoke --tasks BinFill --episode-ids 0 --occ-mode none
run_condition clean --occ-mode none
run_condition occ_burst --occ-mode burst --occ-prob .30
state=DONE

