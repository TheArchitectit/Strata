"""KV snapshot prototype: re-prefill vs restore, same 32k prompt.

Steps: (1) fresh engine, one GEN to warm the cache and write MUSE_KV_SNAPSHOT; (2) a second fresh engine with
MUSE_KV_RESUME preloads it; the same GEN must report RESUME and skip the prefill. Timings are wall clock around GEN.
"""
import os
import random
import subprocess
import sys
import time

EXE = "/mnt/data2/strata-10460-restore/build/strata-muse"
MODEL = "/mnt/data2/AI/Models/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf"
SNAP = "/tmp/muse-kv-snapshot.bin"
N = 32768

random.seed(7)
ids = [random.randrange(200000) for _ in range(N)]
line = "GEN 1 temperature=0 ignore_eos=1 " + ",".join(map(str, ids)) + "\n"


def run(env_extra):
    env = dict(os.environ, **env_extra)
    p = subprocess.Popen([EXE, "--serve", "--model", MODEL, "--max-context", "131072", "--kv", "q8",
                          "--tier-hot", "52", "--chunk", "256"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    p.stdout.readline()                       # READY
    t0 = time.time()
    p.stdin.write(line)
    p.stdin.flush()
    resume, done, toks = None, None, []
    while True:
        out = p.stdout.readline()
        if not out:
            raise SystemExit("engine closed the pipe")
        if out.startswith("RESUME "):
            resume = int(out.split()[1])
        if out.startswith("T "):
            toks.append(out.split()[1])
        if out.startswith("DONE "):
            done = out.split()
            break
    wall = time.time() - t0
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    try:
        p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        p.kill()
    err = p.stderr.read()
    return resume, done, wall, err, toks


if len(sys.argv) > 1 and sys.argv[1] == "resume":
    resume, done, wall, err, toks = run({"MUSE_KV_RESUME": SNAP})
else:
    resume, done, wall, err, toks = run({"MUSE_KV_SNAPSHOT": SNAP})

print("resume", resume, "done", done, "wall %.2f s" % wall, "tokens", toks)
print("stderr:", err.strip().splitlines()[-3:])
print("snapshot bytes", os.path.getsize(SNAP) if os.path.exists(SNAP) else 0)
