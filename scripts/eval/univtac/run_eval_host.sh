#!/usr/bin/env bash
# One host's share of a multi-host UniVTac eval (see cluster_plan.py / cluster_eval.sh).
#
#   bash run_eval_host.sh <alias> <run_dir>        # normally started by cluster_eval.sh
#
# One policy server + N pinned Isaac workers per host, with the changes a shared
# disk across 8 VMs needs:
#   * the queue is <run_dir>/hosts/<alias>/queue.txt, written by cluster_plan.py
#     and claimed only by this host's workers (flock is per-kernel on virtiofs);
#   * each worker passes its own deploy config (<tag>_<alias>_w<k>.yml), so
#     UniVTac's output dir is unique per worker -- no same-second collisions,
#     no mixing with other runs' `deploy/` logs;
#   * everything this host writes goes under hosts/<alias>/;
#   * the single-instance lock lives on the local boot disk (/tmp);
#   * one seed per Isaac process, each in its own session, so teardown kills
#     the whole tree (timeout puts the python in its own process group, which
#     `pkill -P` misses);
#   * w1 starts only after w0 is through Isaac init: the first start on a VM
#     compiles shaders into the local cache, and concurrent first inits hung
#     for hours;
#   * an attempt that is not through init in INIT_TIMEOUT is killed and retried;
#   * an episode that raised (UniVTac logs "Seed N occurred exception", typically
#     the 120 s reset timeout) but has not exited HANG_GRACE s later is ended --
#     Isaac often hangs in shutdown instead of exiting, and the episode is already
#     scored as errored;
#   * actions run at demo pace (IK + ticks_per_slot physics ticks, default 2); the
#     full-plan delta_ee executor is not supported.
set -uo pipefail
ALIAS=${1:?usage: run_eval_host.sh <alias> <run_dir>}
RUN=$(cd "${2:?usage: run_eval_host.sh <alias> <run_dir>}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
UNIVTAC=${UNIVTAC_ROOT:?set UNIVTAC_ROOT to the patched UniVTAC checkout}
SERVER_PY=${SERVER_PY:?set SERVER_PY to the python of the flexpi env (policy server)}
UNIVTAC_PY=${UNIVTAC_PY:?set UNIVTAC_PY to the python of the UniVTAC / Isaac Sim env}
HD=$RUN/hosts/$ALIAS

GPU=0; PORT=8730
SERVER_CORES=${SERVER_CORES:-4}
EP_TIMEOUT=${EP_TIMEOUT:-14400}      # s per episode; worst seen ~10.7k
INIT_TIMEOUT=${INIT_TIMEOUT:-2700}   # s until "Task init finish"
INIT_TRIES=${INIT_TRIES:-2}
HANG_GRACE=${HANG_GRACE:-180}        # s an errored episode gets to exit before it is ended

export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=$GPU

mkdir -p "$HD/logs" "$HD/deploy"
log(){ echo "[$(date '+%F %T')] $ALIAS $*" | tee -a "$HD/run.log"; }
die(){ log "FATAL: $*"; exit 1; }
P(){ python3 "$HERE/cluster_plan.py" "$@"; }
meta(){ python3 -c "import json,sys;print(json.load(open('$RUN/meta.json'))[sys.argv[1]])" "$1"; }
TAG=$(meta tag); CKPT=$(meta ckpt); WORKERS=$(meta workers)
# Arm: "baseline" (flex-pi, no tactile stream) by default; "tactile_vis" runs flex-pi + 4DTac
# (MoGe-3 on head and wrist, pad-frame tokens, 26-D condition, frozen renderer in the checkpoint).
ARM=$(python3 -c "import json;print(json.load(open('$RUN/meta.json')).get('arm','baseline'))")
TASK_CONFIG=$(python3 -c "import json;print(json.load(open('$RUN/meta.json')).get('task_config') or '')")
if [ "$ARM" = "tactile_vis" ]; then
  # The server keeps per-episode state for the renderer's causal condition terms.
  NO_TAC="--tactile-vis"; WANT_TACTILE=true
  TASK_CONFIG=${TASK_CONFIG:-univtac_4dtac}
else
  NO_TAC="--no-tactile"; WANT_TACTILE=false
  TASK_CONFIG=${TASK_CONFIG:-univtac_flexpi}
fi
# Default: the checkpoint's own stats. meta.json may override, which is required
# to run a FOREIGN checkpoint (e.g. flexpi-libero) on UniVTac: LIBERO's action
# std is ~500x UniVTac's, so its own stats de-normalise into the wrong units and
# every command is rejected by cuRobo.
CHUNK_EXEC=$(python3 -c "import json;v=json.load(open('$RUN/meta.json')).get('chunk_exec');print('' if v is None else int(v))")   # optional per-run override of deploy.yml chunk_exec; unset = deploy.yml value
ASYNC_D=$(python3 -c "import json;print(int(json.load(open('$RUN/meta.json')).get('async_d') or 0))")   # [async] emulated inference latency in control steps (0 = synchronous; ChunkSchedule)
FLEXPI_REPO=$(python3 -c "import json;print(json.load(open('$RUN/meta.json')).get('flexpi_repo') or '$REPO/flexpi')")   # model code + configs the SERVER loads; its src/ goes first on PYTHONPATH
POINTMAP=$(python3 -c "import json;print(int(json.load(open('$RUN/meta.json')).get('pointmap',0)))")   # 1 = feed MoGe pseudo-depth to the pointmap stream (FLEXPI_POINTMAP)
JPEG_RT=$(python3 -c "import json;print(json.load(open('$RUN/meta.json')).get('jpeg_roundtrip') or '')")   # 1 = JPEG round-trip eval frames like the recorder
GRASP_THR_JSON=$(python3 -c "import json;v=json.load(open('$RUN/meta.json')).get('grasp_thr');print(json.dumps(v) if v else '')")   # optional {task: mm} (or one number) adaptive-grasp threshold; unset = task cfg
gthr(){ [ -n "$GRASP_THR_JSON" ] && python3 -c "import json,sys;d=json.loads(sys.argv[1]);v=d.get(sys.argv[2]) if isinstance(d,dict) else d;print('' if v is None else v)" "$GRASP_THR_JSON" "$1"; }
MOGE_RB=$(python3 -c "import json;print(json.load(open('$RUN/meta.json')).get('moge_swap_rb') or '')")   # 1 = MoGe sees R/B-swapped frames like the training caches
TICKS=$(python3 -c "import json;print(json.load(open('$RUN/meta.json')).get('ticks_per_slot',2))")   # physics ticks per action (FLEXPI_TICKS_PER_SLOT); 2 = demo pace
STATS=$(python3 -c "import json;print(json.load(open('$RUN/meta.json')).get('stats') or '')")
[ -n "$STATS" ] || STATS="$(dirname "$(dirname "$(dirname "$CKPT")")")/dataset_stats.json"

# --- single-instance lock (local disk) --------------------------------------
exec 9> /tmp/univtac_eval.lock
flock -n 9 || die "another eval holds /tmp/univtac_eval.lock on $(hostname)"

# --- preflight --------------------------------------------------------------
pgrep -fa "[s]cripts/eval_policy.py|[f]lexpi_server.py" && die "stale eval processes on this host"
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && die "port $PORT already served"
used=$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)
[ "$used" -lt 1024 ] || die "GPU already has ${used} MiB in use"
command -v ffmpeg >/dev/null || die "ffmpeg not on PATH"
[ -f "$CKPT" ]  || die "no checkpoint $CKPT"
[ -f "$STATS" ] || die "no dataset_stats.json at $STATS"
for f in "$REPO"/univtac_policy/FlexPiTactile/*.py; do
  cmp -s "$f" "$UNIVTAC/policy/FlexPiTactile/$(basename "$f")" \
    || die "UniVTAC plug-in differs from repo: $(basename "$f")"
done
[ -s "$HD/queue.txt" ] || die "empty queue $HD/queue.txt"
case $TICKS in ''|*[!0-9]*|0) die "ticks_per_slot must be an integer >= 1 (got '$TICKS'); the full-plan delta_ee executor was removed";; esac
# grasp_thr is read by UniVTac's eval_policy.py only once univtac_patches/univtac_eval.patch is applied;
# an unpatched checkout would silently run with the released thresholds.
[ -z "$GRASP_THR_JSON" ] || grep -q UNIVTAC_GRASP_THR "$UNIVTAC/scripts/eval_policy.py" \
  || die "meta sets grasp_thr but $UNIVTAC is unpatched: git -C $UNIVTAC apply $HERE/univtac_patches/univtac_eval.patch"

NCORE=$(nproc)
CPW=$(( (NCORE - SERVER_CORES) / WORKERS ))
[ "$CPW" -ge 2 ] || die "$WORKERS workers leave <2 cores each"

log "host $(hostname) | $(nvidia-smi -i $GPU --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
log "ckpt $CKPT (arm=$ARM, task-config=$TASK_CONFIG, ticks_per_slot=$TICKS, chunk_exec=${CHUNK_EXEC:-yml}, async_d=$ASYNC_D, grasp_thr=${GRASP_THR_JSON:-task cfg})"
log "queue $(wc -l < "$HD/queue.txt") items | 1 server (cores $((NCORE-SERVER_CORES))-$((NCORE-1))) + $WORKERS workers x $CPW cores"
hostname > "$HD/hostname"
(cd "$REPO" && git rev-parse HEAD > "$HD/git_rev.txt" 2>/dev/null)

nvidia-smi dmon -i $GPU -s mu -d 60 -o T > "$HD/gpu_dmon.log" 2>&1 &
DMON=$!

# --- policy server ----------------------------------------------------------
start_server(){
  FLEXPI_JPEG_ROUNDTRIP="$JPEG_RT" FLEXPI_POINTMAP="$POINTMAP" FLEXPI_MOGE_SWAP_RB="$MOGE_RB" PYTHONPATH="$FLEXPI_REPO/src${PYTHONPATH:+:$PYTHONPATH}" setsid taskset -c "$((NCORE-SERVER_CORES))-$((NCORE-1))" "$SERVER_PY" \
    "$REPO/univtac_policy/FlexPiTactile/flexpi_server.py" \
    --ckpt "$CKPT" --port $PORT --dataset-stats "$STATS" $NO_TAC \
    --task-config "$TASK_CONFIG" --flexpi-repo "$FLEXPI_REPO" \
    >> "$HD/server.log" 2>&1 &
  echo $! > "$HD/server.pid"
}
healthy(){ curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; }
wait_healthy(){ for _ in $(seq 1 180); do healthy && return 0; sleep 5; done; return 1; }
kill_sess(){ [ -n "${1:-}" ] || return; pkill -TERM -s "$1" 2>/dev/null; sleep 5; pkill -KILL -s "$1" 2>/dev/null; }

cleanup(){
  kill $WATCHDOG $DMON "${pids[@]}" 2>/dev/null     # worker loops first: no new claims
  for f in "$HD"/w*.sid; do [ -f "$f" ] && kill_sess "$(cat "$f")"; rm -f "$f"; done
  kill_sess "$(cat "$HD/server.pid" 2>/dev/null)"
  log "stopped"
}
WATCHDOG=""; pids=()
rm -f "$HD/DONE" "$HD/.w0_init_ok"
trap cleanup EXIT
trap 'log "interrupted"; exit 130' INT TERM

start_server
wait_healthy || die "server not healthy after 15 min -- see server.log"
h=$(curl -s http://127.0.0.1:$PORT/health)
log "server ready: $h"
case $h in *'"tactile":'"$WANT_TACTILE"*) ;;
  *) die "server tactile mode != $WANT_TACTILE (arm=$ARM); health: $h";; esac
(
  while sleep 60; do
    healthy && continue
    sleep 30; healthy && continue
    echo "[$(date '+%F %T')] $ALIAS watchdog: server unhealthy, restarting" >> "$HD/run.log"
    kill_sess "$(cat "$HD/server.pid")"; sleep 5
    start_server; wait_healthy
  done
) &
WATCHDOG=$!

# --- rollout workers --------------------------------------------------------
worker(){
  local k=$1 c0=$(( $1 * CPW )) c1=$(( $1 * CPW + CPW - 1 ))
  export OMP_NUM_THREADS=$CPW MKL_NUM_THREADS=$CPW OPENBLAS_NUM_THREADS=$CPW \
         NUMEXPR_NUM_THREADS=$CPW TBB_NUM_THREADS=$CPW
  export FLEXPI_SERVER="http://127.0.0.1:$PORT"
  local dep="$HD/deploy/${TAG}_${ALIAS}_w$k.yml"
  cp "$UNIVTAC/policy/FlexPiTactile/deploy.yml" "$dep"
  [ -n "$CHUNK_EXEC" ] && sed -i "s/^chunk_exec:.*/chunk_exec: $CHUNK_EXEC/" "$dep"
  local item t s try lf pid t0 rc
  while item=$(P claim --host-dir "$HD" --worker "w$k"); do
    read -r t s <<< "$item"
    for (( try=1; try<=INIT_TRIES; try++ )); do
      until healthy; do sleep 30; done
      lf="$HD/logs/w${k}_${t}_${s}_a$try.log"
      echo "[$(date '+%F %T')] $ALIAS w$k start $t $s try $try (cores $c0-$c1)" >> "$HD/run.log"
      # -k: after an episode errors, UniVTac raises and Isaac hangs in shutdown
      # ignoring SIGTERM. Plain `timeout` then never fires and the worker sits
      # idle indefinitely — measured at 9h56m on two hosts before being killed
      # by hand. --kill-after escalates to SIGKILL 60 s later.
      ( cd "$UNIVTAC" && exec setsid env FLEXPI_ASYNC_D="$ASYNC_D" UNIVTAC_TASK="$t" FLEXPI_TICKS_PER_SLOT="$TICKS" UNIVTAC_GRASP_THR="$(gthr "$t")" timeout -k 60 $(( EP_TIMEOUT + 900 )) \
          taskset -c "$c0-$c1" "$UNIVTAC_PY" scripts/eval_policy.py \
          "$t" clean "$dep" --start_seed "$s" --max_seed "$s" --total_num 1 ) > "$lf" 2>&1 &
      pid=$!; echo $pid > "$HD/w$k.sid"; t0=$(date +%s); rc=""
      while kill -0 $pid 2>/dev/null; do
        if grep -q "Task init finish" "$lf"; then
          [ "$k" = 0 ] && touch "$HD/.w0_init_ok"
          break
        fi
        if [ $(( $(date +%s) - t0 )) -gt "$INIT_TIMEOUT" ]; then
          echo "[$(date '+%F %T')] $ALIAS w$k INIT TIMEOUT $t $s try $try -- killing" >> "$HD/run.log"
          kill_sess $pid; rc=init_timeout; break
        fi
        sleep 20
      done
      # After init: watch for an episode that raised but never exits (see header).
      local err_at=0
      while [ -z "$rc" ] && kill -0 $pid 2>/dev/null; do
        if [ "$err_at" -eq 0 ] && grep -aq "Seed $s occurred exception" "$lf" 2>/dev/null; then
          err_at=$(date +%s)
        fi
        if [ "$err_at" -gt 0 ] && [ $(( $(date +%s) - err_at )) -gt "$HANG_GRACE" ]; then
          echo "[$(date '+%F %T')] $ALIAS w$k watchdog: $t $s raised but did not exit in ${HANG_GRACE}s; ending session $pid" >> "$HD/run.log"
          kill_sess $pid; rc=hung_after_error; break
        fi
        sleep 20
      done
      wait $pid; local ec=$?; [ -n "$rc" ] || rc=$ec
      rm -f "$HD/w$k.sid"
      echo "$(date '+%F %T') w$k $t $s try$try rc=$rc" >> "$HD/rc.txt"
      echo "[$(date '+%F %T')] $ALIAS w$k done  $t $s rc=$rc" >> "$HD/run.log"
      [ "$k" = 0 ] && touch "$HD/.w0_init_ok"     # never leave w1 waiting
      P tally --run-dir "$RUN" --host "$ALIAS" > /dev/null 2>&1
      sleep 2
      [ "$rc" = init_timeout ] || break
    done
  done
}

for (( k=0; k<WORKERS; k++ )); do
  if [ "$k" -gt 0 ]; then
    for _ in $(seq 1 360); do [ -f "$HD/.w0_init_ok" ] && break; sleep 10; done
    sleep 20
  fi
  worker $k & pids+=($!)
done
wait "${pids[@]}"

log "queue drained"
P tally --run-dir "$RUN" --host "$ALIAS" | tee -a "$HD/run.log"
date '+%F %T' > "$HD/DONE"
