#!/usr/bin/env bash
# Gates for one PR worktree, all inside the sandbox. usage: gates.sh <worktree>
# Writes nothing outside the worktree; prints one summary block.
# Exit status: 0 when every gate passed, otherwise the container's status.
set -u
wt="$(cd "$1" && pwd)" || exit 2
export SUPPRESS_BOLTDB_WARNING=1
nice -n 15 "$(dirname "$0")/run.sh" "$wt" bash -c '
  export MOJO=mojo MOJO_DLLM_GPU_ARCH=sm_80
  mkdir -p build/tests
  bash scripts/run-tests.sh > /tmp/tests.log 2>&1; t=$?
  mojo format -q src tests bench; f=$?
  bash scripts/build.sh > /tmp/build.log 2>&1; b=$?
  python scripts/gen_fixtures.py > /tmp/gen.log 2>&1; g=$?
  echo "tests rc=$t | $(grep -E "^OK:|^FAIL|failed" /tmp/tests.log | tail -2 | tr "\n" " ")"
  echo "format rc=$f  build rc=$b  gen_fixtures rc=$g"
  [ $b -eq 0 ] || tail -5 /tmp/build.log
  [ $g -eq 0 ] || tail -5 /tmp/gen.log
  [ $t -eq 0 ] || grep -E "FAIL|error" /tmp/tests.log | head -8
  [ $((t + f + b + g)) -eq 0 ]
'
rc=$?
echo "rc(container)=$rc"
echo "tree changes after format+regen: $(git -C "$wt" status --porcelain -- src tests bench scripts | grep -v '^??' | wc -l) modified, untracked: $(git -C "$wt" status --porcelain -- tests | grep -c '^??')"
git -C "$wt" status --porcelain -- src tests bench scripts | head -5
exit "$rc"
