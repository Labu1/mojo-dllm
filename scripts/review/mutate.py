"""Mutants with separate build and run outcomes. usage: mutate.py <worktree> <spec.json>
spec: {"mutants":[{"name","file","old","new","run": "<bash run inside the sandbox>"}], "control": "<bash>"}
The run command must exit non-zero when a test fails. Outcome: KILLED rc=N / SURVIVED / TIMEOUT."""
import hashlib, json, os, pathlib, subprocess, sys
HERE = pathlib.Path(__file__).resolve().parent
wt = pathlib.Path(sys.argv[1]).resolve(); spec = json.load(open(sys.argv[2]))
env = {**os.environ, "SUPPRESS_BOLTDB_WARNING": "1"}
def go(cmd):
    try:
        p = subprocess.run(["nice", "-n", "15", str(HERE / "run.sh"), str(wt), "bash", "-c", "export MOJO=mojo MOJO_DLLM_GPU_ARCH=sm_80; mkdir -p build/tests; " + cmd],
                           capture_output=True, text=True, timeout=1500, env=env)
    except subprocess.TimeoutExpired:
        return None, ""
    return p.returncode, (p.stdout + p.stderr)
def tail(out):
    keep = [l.strip()[:120] for l in out.splitlines() if any(k in l for k in ("FAIL [", "Summary", "rc=", "Error", "error:", "Segmentation", "signal", "Assertion"))]
    return keep[-3:]
rc, out = go(spec["control"]); print(f"CONTROL before: rc={rc} {tail(out)}", flush=True)
if rc != 0: sys.exit(3)
for m in spec["mutants"]:
    f = wt / m["file"]; pristine = f.read_bytes(); h = hashlib.sha256(pristine).hexdigest(); s = pristine.decode()
    if s.count(m["old"]) != 1:
        print(f"MUTANT {m['name']}: pattern count {s.count(m['old'])}, NOT APPLIED", flush=True); continue
    f.write_text(s.replace(m["old"], m["new"]))
    assert m["new"] in f.read_text() and f.read_bytes() != pristine, "mutation did not land"
    try:
        rc, out = go(m["run"])
    finally:
        f.write_bytes(pristine); assert hashlib.sha256(f.read_bytes()).hexdigest() == h, "RESTORE MISMATCH"
    res = "TIMEOUT" if rc is None else ("SURVIVED" if rc == 0 else f"KILLED rc={rc}")
    print(f"MUTANT {m['name']}: {res} {tail(out)}", flush=True)
rc, out = go(spec["control"]); print(f"CONTROL after: rc={rc} {tail(out)}", flush=True)
print("dirty tracked files:", subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=wt, capture_output=True, text=True).stdout.count("\n"))
