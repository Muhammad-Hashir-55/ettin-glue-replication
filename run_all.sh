#!/usr/bin/env bash
# run_all.sh : train everything that is left, one stage after another (never two jobs on the GPU at once).
#
#   tmux new -s ettin                    # so that closing the terminal does not stop the run
#   cd <project folder> && bash run_all.sh
#   (detach with Ctrl+b d, come back with: tmux attach -t ettin)
#
# What it runs, in this order:
#   enc17     : encoder 17m, all 8 GLUE tasks (about 3.6 h)             -> results/encoder-17m/
#   epochtest : 10 minute check, SST-2 and QNLI with 2-epoch schedules  -> results_ep2/
#   enc32     : encoder 32m, all 8 GLUE tasks (about 8 h)               -> results/encoder-32m/
#   enc68     : encoder 68m, all 8 GLUE tasks (about 22 h)              -> results/encoder-68m/
#   dec17 dec32 dec68 : decoders on MNLI (about 2 h, 4 h, 10 h)         -> results/decoder-<size>/
#
# A stage is SKIPPED when its results are already there, meaning every run it needs has its result.json
# (for example enc17 is skipped while results/encoder-17m/ is complete, and it runs again if you delete that folder).
# A stage that is only half finished is started again and only does the missing runs.
#
# Where things go:
#   logs/run_all.log            one line per stage start / end / failure, plus a progress table after every stage
#   logs/<stage name>/run.log   the full output of each stage (appended to when you start again)
#   results/<arch>-<size>/...   one folder per model (the code does this itself), finished runs are skipped on restart
#   reports/<name>/             a report snapshot (tables, figures, csv) after every stage, and reports/final_* at the end
#
# Options (environment variables):
#   STAGES="enc32 enc68"        run only some stages (default: all of them, in the order above)
#   FORCE=1                     do not skip complete stages (runs that already have a result.json are still skipped)
#   REQUIRE_GPU=0               allow running without a GPU (only for testing, it is far too slow for real runs)
#   DRY_RUN=1                   print the commands without running them
#
# Safe to stop (Ctrl+C) and to start again: finished runs are never repeated.
# A stage that crashes is retried up to 3 times before the script moves on to the next stage.

set -u -o pipefail

SELF="$(readlink -f "$0")"
cd "$(dirname "$SELF")" || exit 1

# keep the laptop awake while this runs (only if the system allows it)
if [ -z "${ETTIN_INHIBITED:-}" ] && command -v systemd-inhibit >/dev/null 2>&1 \
   && systemd-inhibit --what=sleep:idle --who=ettin-glue --why=check true >/dev/null 2>&1; then
  export ETTIN_INHIBITED=1
  exec systemd-inhibit --what=sleep:idle --who=ettin-glue --why="long training run" bash "$SELF" "$@"
fi

if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

STAGES="${STAGES:-enc17 epochtest enc32 enc68 dec17 dec32 dec68}"
FORCE="${FORCE:-0}"
PY="python -u"
MASTER="logs/run_all.log"
mkdir -p logs reports

say() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$MASTER"; }

# only one copy at a time (two jobs on one GPU slow each other down and distort the timings)
exec 9>logs/.run_all.lock
if ! flock -n 9; then
  echo "run_all.sh is already running (lock file logs/.run_all.lock). Stop it first, or check: tmux attach -t ettin"
  exit 1
fi

trap 'say "INTERRUPTED: stopping. Start again with the same command, finished runs are kept."; exit 130' INT TERM

if [ "${DRY_RUN:-0}" != 1 ] && [ "${REQUIRE_GPU:-1}" = 1 ]; then
  if ! python - <<'EOF'
import sys
import torch
if not torch.cuda.is_available():
    sys.exit(1)
print("GPU:", torch.cuda.get_device_name(0))
EOF
  then
    say "ABORT: CUDA is not available (check nvidia-smi and that the .venv is active). Nothing was started."
    exit 1
  fi
fi

free_gb=$(df -BG --output=avail . 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -n "${free_gb:-}" ] && [ "$free_gb" -lt 5 ]; then
  say "WARNING: only ${free_gb} GB of free disk space. The runs need very little, but model downloads and checkpoints do."
fi

declare -a SUMMARY=()
ANY_FAILED=0
T_ALL=$(date +%s)

hms() { local s=$1; printf '%dh%02dm' $((s / 3600)) $(((s % 3600) / 60)); }

# run_stage <stage name> <log folder name> <command...>
run_stage() {
  local name=$1 dir=$2
  shift 2
  mkdir -p "logs/$dir"
  if [ "${DRY_RUN:-0}" = 1 ]; then
    say "DRY RUN  $name: $*"
    SUMMARY+=("$name: dry run")
    return 0
  fi
  local t0 rc=1 try=1
  t0=$(date +%s)
  while [ "$try" -le 3 ]; do
    say "START   $name (attempt $try)  log: logs/$dir/run.log"
    say "        $*"
    "$@" 2>&1 | tee -a "logs/$dir/run.log"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ]; then
      break
    fi
    say "FAILED  $name with exit code $rc (see logs/$dir/run.log)"
    try=$((try + 1))
    if [ "$try" -le 3 ]; then
      say "        retrying in 30 s (finished runs are skipped)"
      sleep 30
    fi
  done
  local dt=$(($(date +%s) - t0))
  if [ "$rc" -eq 0 ]; then
    say "DONE    $name in $(hms "$dt")"
    SUMMARY+=("$name: OK ($(hms "$dt"))")
  else
    say "GAVE UP $name after 3 attempts ($(hms "$dt"))"
    SUMMARY+=("$name: FAILED")
    ANY_FAILED=1
  fi
  return "$rc"
}

# snapshot <report name> <results dir> [convention]
snapshot() {
  local name=$1 rdir=$2 conv=${3:-modernbert}
  if [ "${DRY_RUN:-0}" = 1 ]; then
    say "DRY RUN  report $name from $rdir"
    return 0
  fi
  mkdir -p logs/reports
  if $PY -m ettin_glue.report --results-dir "$rdir" --out "reports/$name" --convention "$conv" >"logs/reports/$name.log" 2>&1; then
    say "REPORT  reports/$name"
  else
    say "REPORT  $name failed (see logs/reports/$name.log), the training itself is not affected"
  fi
}

# progress <arch> <sizes...>   (appends the done/expected table to the master log)
progress() {
  [ "${DRY_RUN:-0}" = 1 ] && return 0
  local arch=$1
  shift
  local extra=()
  [ "$arch" = decoder ] && extra=(--tasks mnli)
  { echo "--- progress ($arch $*)"; $PY -m ettin_glue.progress --profile standard --arch "$arch" --sizes "$@" "${extra[@]}"; } 2>&1 | tee -a "$MASTER"
}

# stage_complete <arch> <size> [task...] : exit 0 when every sweep and seed run of the standard profile has its result.json
stage_complete() {
  python - "$@" <<'PYEOF'
import sys
from pathlib import Path
from ettin_glue.progress import progress_table
arch, size, *tasks = sys.argv[1:]
t = progress_table(Path("results"), "standard", arch, [size], tasks or None)
ok = all(int(c.split("/")[0]) >= int(c.split("/")[1]) for col in t.columns for c in t[col])
sys.exit(0 if ok else 1)
PYEOF
}

# epochtest_complete : exit 0 when the 3 learning rates of SST-2 and QNLI are finished in results_ep2/
epochtest_complete() {
  local t n
  for t in sst2 qnli; do
    n=$(ls results_ep2/encoder-17m/$t/sweep/*/result.json 2>/dev/null | wc -l)
    [ "$n" -ge 3 ] || return 1
  done
}

# skip_note <stage name> <where>
skip_note() {
  say "SKIP    $1: already complete in $2 (use FORCE=1 to run it anyway)"
  SUMMARY+=("$1: skipped, already complete")
}

# model_stage <arch> <size> [task...] : train one model (all tasks, or only the listed ones) unless it is already complete
model_stage() {
  local arch=$1 size=$2
  shift 2
  local name="$arch-$size" rep="after_$arch-$size" extra=()
  [ "$#" -gt 0 ] && extra=(--tasks "$@")
  if [ "$FORCE" != 1 ] && stage_complete "$arch" "$size" "$@"; then
    skip_note "$name" "results/$name/"
    [ -f "reports/$rep/tables.md" ] || snapshot "$rep" results
    return 0
  fi
  run_stage "$name" "$name" $PY -m ettin_glue.sweep all --arch "$arch" --sizes "$size" "${extra[@]}" --profile standard
  progress "$arch" 17m 32m 68m
  snapshot "$rep" results
}

say "run_all.sh started. Stages: $STAGES"

for s in $STAGES; do
  case "$s" in
    enc17 | enc32 | enc68)
      model_stage encoder "${s#enc}m"
      ;;
    dec17 | dec32 | dec68)
      model_stage decoder "${s#dec}m" mnli
      ;;
    epochtest)
      if [ "$FORCE" != 1 ] && epochtest_complete; then
        skip_note "epochtest" "results_ep2/"
        [ -f "reports/epoch_test/tables.md" ] || snapshot "epoch_test" results_ep2
      else
        run_stage "epochtest" "epochtest" $PY -m ettin_glue.sweep sweep --sizes 17m --tasks sst2 qnli \
          --epochs sst2=2 qnli=2 --lrs 5e-5 8e-5 1e-4 --results-dir results_ep2
        snapshot "epoch_test" results_ep2
      fi
      ;;
    *)
      say "unknown stage '$s' (valid: enc17 epochtest enc32 enc68 dec17 dec32 dec68), skipping"
      ;;
  esac
done

for conv in modernbert accuracy f1; do
  snapshot "final_$conv" results "$conv"
done

say "=========== SUMMARY (total $(hms $(($(date +%s) - T_ALL)))) ==========="
for line in "${SUMMARY[@]}"; do
  say "  $line"
done
if [ "$ANY_FAILED" -eq 0 ]; then
  say "ALL STAGES FINISHED. Send me results/ , reports/ and logs/ (zip them, no checkpoints)."
else
  say "SOME STAGES FAILED. Start the same command again to retry them, or send me logs/run_all.log and the failing logs/<stage>/run.log."
fi
exit "$ANY_FAILED"
