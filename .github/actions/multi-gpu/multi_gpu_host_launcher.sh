#!/usr/bin/env bash
# Seed the shared test queue, launch per-GPU workers and reconcile their results.
set -eu
runtime_dir="$(mktemp -d "${RUNNER_TEMP:-/tmp}/mgpu-runtime.XXXXXX")"
mkdir -p "$runtime_dir"

# Directory-based work queue (atomic os.rename pattern; conftest claims entries
# via os.rename(queue/X, inflight/<shard>/X) — POSIX rename is atomic on the
# same filesystem, so two shards racing on the same entry are kernel-serialized:
# one wins, the other gets ENOENT and moves on). Each pending test path is
# materialized as an empty file in queue/ with '/' slugged to '__' so it's a
# flat filename.
#
# Subdirs:
#   queue/<slug>             — pending claims
#   inflight/<shard>/<slug>  — claimed by this shard, test in flight
#   done/<shard>/<slug>      — test exited cleanly
#
# At job-end the reconciler below asserts queue/ + inflight/ are empty — if
# either is non-empty the job FAILS (silent-drop signal: never claimed OR
# claimed but crashed mid-test).
queue_root="$runtime_dir/queue"
mkdir -p "$queue_root/queue" "$queue_root/inflight" "$queue_root/done"
IFS=',' read -ra _paths <<< "$PATHS"  # split the comma-separated PATHS into the _paths array
for path in "${_paths[@]}"; do
  [ -n "$path" ] || continue          # skip empty entries (PATHS has a trailing comma)
  slug="${path//\//__}"               # flatten to a filename: replace every '/' with '__'
  : > "$queue_root/queue/$slug"       # create an empty marker file (':' = no-op, '>' creates it)
done
echo "::notice::seeded work queue with $(ls -1 "$queue_root/queue" | wc -l) entries"

# Group worker logs after the run.
logs_dir="$runtime_dir/logs"
mkdir -p "$logs_dir"

if nvidia-smi -L | grep -q "^  MIG "; then
  mapfile -t MIGS < <(nvidia-smi -L | awk -F'UUID: ' '/^  MIG /{print $2}' | tr -d ')')
  CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${MIGS[*]}")
  export CUDA_VISIBLE_DEVICES
fi
if [ -n "${WARP_CACHE_HOST_DIR:-}" ]; then
  mkdir -p "$WARP_CACHE_HOST_DIR"
  export WARP_CACHE_PATH="$WARP_CACHE_HOST_DIR"
fi
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
export ISAACLAB_TEST_QUEUE="$queue_root" TEST_INCLUDE_FILES="$INCLUDE_FILES"
export MGPU_RUNTIME_DIR="$runtime_dir"
shard_rc=0
bash .github/actions/multi-gpu/multi_gpu_shard_runner.sh || shard_rc=$?

shopt -s nullglob
for log in "$logs_dir"/cuda-*.log; do
  cuda=$(basename "$log" .log | sed s/cuda-//)  # extract N from "cuda-N.log"
  echo "::group::shard cuda:${cuda} log"
  cat "$log"
  echo "::endgroup::"
done

# Reconciler — silent-drop guard. Anything left in queue/ was never claimed by
# any shard (work-queue starvation). Anything still in inflight/<shard>/ was
# claimed but never moved to done/ (shard crashed mid-test). Either is a
# silent-drop signal that the shard exit alone can't surface. Fail the job and
# name the orphans.
echo "::group::work-queue reconciler"
unclaimed=$(ls -1 "$queue_root/queue" 2>/dev/null | wc -l)  # files still pending (never claimed)
if [ "$unclaimed" -gt 0 ]; then
  echo "::error::${unclaimed} test(s) never claimed by any shard:"
  ls -1 "$queue_root/queue" | sed 's|__|/|g; s/^/  /'  # decode '__' back to '/', indent for the log
fi
orphans=0
for shard_dir in "$queue_root/inflight"/*/; do  # each inflight/<shard>/ dir (the /*/ matches dirs only)
  [ -d "$shard_dir" ] || continue               # skip if the glob matched nothing
  count=$(ls -1 "$shard_dir" 2>/dev/null | wc -l)
  if [ "$count" -gt 0 ]; then
    echo "::error::$(basename "$shard_dir") claimed but never finished ${count} test(s):"
    ls -1 "$shard_dir" | sed 's|__|/|g; s/^/  /'  # decode '__' back to '/', indent
    orphans=$((orphans + count))                  # $(( )) = integer arithmetic
  fi
done
done_total=$(find "$queue_root/done" -type f 2>/dev/null | wc -l)
echo "::notice::reconciler: done=${done_total} unclaimed=${unclaimed} orphans=${orphans}"
echo "::endgroup::"

# Treat reconciler signals as fatal even if all shards exited 0.
if [ "$unclaimed" -gt 0 ] || [ "$orphans" -gt 0 ]; then
  echo "::error::silent-drop detected — see reconciler group above"
  [ "$shard_rc" -eq 0 ] && shard_rc=2  # clean shard exit but drops found -> force a non-zero code
fi

# Export the runtime directory so the downstream "Aggregated test summary" step
# can locate the done/<shard>/<slug> work distribution and the per-shard logs.
echo "MGPU_RUNTIME_DIR=$runtime_dir" >> "$GITHUB_ENV"  # export to later workflow steps via GitHub's env file

exit "$shard_rc"
