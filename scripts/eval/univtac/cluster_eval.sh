#!/usr/bin/env bash
# Coordinator for a UniVTAC eval spread over one or more GPU hosts that share a file system
# (run from the first host; the others are reached through ~/.ssh/config).
#
#   cluster_eval.sh plan      <run_dir> <ckpt> [--dry-run]   # cluster_plan.py plan
#   cluster_eval.sh preflight <run_dir>        # stale procs / GPU / port on every host
#   cluster_eval.sh launch    <run_dir> [hosts] # start the host launcher (hosts w/ a queue):
#                                               #   (run_eval_host.sh on every host)
#   cluster_eval.sh status    <run_dir>
#   cluster_eval.sh stop      <run_dir> [hosts] # kill everything, verify GPUs are free
#   cluster_eval.sh tally     <run_dir>
#   cluster_eval.sh topup     <run_dir> [--dry-run]
#
# Hosts are the aliases in <run_dir>/meta.json; SELF (this machine, default localhost) is run
# locally, the rest over ssh.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CMD=${1:?usage: cluster_eval.sh <plan|preflight|launch|status|stop|tally|topup> <run_dir> ...}
RUN=${2:?run_dir required}; shift 2
SELF=${SELF:-localhost}
P(){ python3 "$HERE/cluster_plan.py" "$@"; }
meta(){ python3 -c "import json,sys;v=json.load(open('$RUN/meta.json'))[sys.argv[1]];print(' '.join(v) if isinstance(v,list) else v)" "$1"; }
on(){ local h=$1; shift; if [ "$h" = "$SELF" ]; then bash -c "$*"; else ssh "$h" "$*"; fi; }
hosts(){ if [ $# -gt 0 ] && [ "${1:0:1}" != "-" ]; then echo "$@"; else meta hosts; fi; }

PROBE='echo "procs=$(pgrep -fc "[s]cripts/eval_policy.py|[f]lexpi_server.py|[n]0_twam.n0_twam_server|[r]un_eval_host") gpu_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)MiB port=$( (curl -sf localhost:8730/health >/dev/null || (exec 3<>/dev/tcp/127.0.0.1/29601) 2>/dev/null) && echo BUSY || echo free) lock=$(flock -n /tmp/univtac_eval.lock true 2>/dev/null && echo free || echo HELD)"'

case $CMD in
plan)
  P plan --run-dir "$RUN" --ckpt "$(realpath "${1:?ckpt}")" "${@:2}" ;;
preflight)
  bad=0
  for h in $(hosts "$@"); do
    r=$(on "$h" "$PROBE" 2>&1); echo "$h: $r"
    case $r in *"procs=0 "*"port=free lock=free"*) u=${r#*gpu_used=}; u=${u%%MiB*}
      [ "${u:-99999}" -lt 1024 ] || bad=1;; *) bad=1;; esac
  done
  [ $bad = 0 ] && echo "PREFLIGHT OK" || { echo "PREFLIGHT FAILED"; exit 1; } ;;
launch)
  LAUNCHER=run_eval_host.sh
  for h in $(hosts "$@"); do
    [ -s "$RUN/hosts/$h/queue.txt" ] || { echo "$h: empty queue, skipped"; continue; }
    on "$h" "setsid nohup bash $HERE/$LAUNCHER $h $RUN >> $RUN/hosts/$h/host.out 2>&1 < /dev/null & echo $h: launched $LAUNCHER pid \$!"
    sleep 30          # stagger the 12 GB checkpoint reads off the shared disk
  done ;;
status)
  for h in $(hosts); do
    hd=$RUN/hosts/$h
    q=$( [ -f "$hd/queue.txt" ] && wc -l < "$hd/queue.txt" || echo 0)
    c=$( [ -f "$hd/claimed.txt" ] && wc -l < "$hd/claimed.txt" || echo 0)
    d=$( [ -f "$hd/rc.txt" ] && wc -l < "$hd/rc.txt" || echo 0)
    st=running; [ -f "$hd/DONE" ] && st=DONE
    printf '%-8s %-7s queued=%-2s claimed=%-2s finished=%-2s | %s\n' "$h" "$st" "$q" "$c" "$d" \
      "$(on "$h" "$PROBE" 2>&1)"
    [ -f "$hd/run.log" ] && tail -2 "$hd/run.log" | sed 's/^/           /'
  done
  echo; P tally --run-dir "$RUN" | tail -n +3 ;;
stop)
  for h in $(hosts "$@"); do
    on "$h" "pkill -TERM -f '[r]un_eval_host.sh $h'; sleep 15;
             pkill -TERM -f '[s]cripts/eval_policy.py'; pkill -TERM -f '[f]lexpi_server.py'; pkill -TERM -f '[n]0_twam.n0_twam_server'; sleep 10;
             pkill -KILL -f '[s]cripts/eval_policy.py'; pkill -KILL -f '[f]lexpi_server.py'; pkill -KILL -f '[n]0_twam.n0_twam_server'; true"
    echo "$h: $(on "$h" "$PROBE" 2>&1)"
  done ;;
tally)
  P tally --run-dir "$RUN" ;;
topup)
  P topup --run-dir "$RUN" "$@" ;;
*) echo "unknown command $CMD"; exit 2 ;;
esac
