"""KV snapshot prototype: re-prefill vs restore, same 32k prompt.

Steps: (1) fresh engine, one GEN to warm the cache and write MUSE_KV_SNAPSHOT; (2) a second fresh engine with
MUSE_KV_RESUME preloads it; the same GEN must report RESUME, skip the prefill and produce the same token.
MUSE_BIN (a directory holding strata-muse) and MUSE_MODEL are read from the environment, as muse_parity.sh does.
"""
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MUSE_BIN = os.environ.get("MUSE_BIN", os.path.join(HERE, "..", "build"))
EXE = os.path.join(MUSE_BIN, "strata-muse")
if not os.path.exists(EXE) and os.path.exists(EXE + ".exe"):
    EXE += ".exe"
MODEL = os.environ.get("MUSE_MODEL")
if not MODEL:
    raise SystemExit("set MUSE_MODEL to the target GGUF")
SNAP = "/tmp/muse-kv-snapshot.bin"
TOKENS = SNAP + ".tokens.json"
N = 32768

random.seed(7)
ids = [random.randrange(200000) for _ in range(N)]
line = "GEN 1 temperature=0 ignore_eos=1 " + ",".join(map(str, ids)) + "\n"


def run(env_extra):
    env = dict(os.environ, **env_extra)
    env["MUSE_PREFIX_CACHE"] = "1"        # RESUME is only printed with the prefix cache reporting on
    p = subprocess.Popen([EXE, "--serve", "--model", MODEL, "--max-context", "131072", "--kv", "q8",
                          "--tier-hot", "52", "--chunk", "256"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        p.stdout.readline()               # READY
        t0 = time.time()
        p.stdin.write(line)
        p.stdin.flush()
        resume, done, toks = None, None, []
        while True:
            out = p.stdout.readline()
            if not out:
                raise SystemExit("engine closed the pipe")
            if out.startswith("ERR"):
                sys.stderr.write(out)
                raise SystemExit(1)
            if out.startswith("RESUME "):
                resume = int(out.split()[1])
            if out.startswith("T "):
                toks.append(int(out.split()[1]))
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
    finally:
        if p.poll() is None:
            p.kill()
    err = p.stderr.read()
    return resume, done, wall, err, toks


if len(sys.argv) > 1 and sys.argv[1] == "resume":
    resume, done, wall, err, toks = run({"MUSE_KV_RESUME": SNAP})
    print("resume", resume, "done", done, "wall %.2f s" % wall, "tokens", toks)
    print("stderr:", err.strip().splitlines()[-3:])
    if resume is None or resume < len(ids) - 1:
        sys.stderr.write("resume %r reused fewer than %d prompt tokens\n" % (resume, len(ids) - 1))
        raise SystemExit(1)
    if not os.path.exists(TOKENS):
        raise SystemExit("%s is missing; run the save step first" % TOKENS)
    with open(TOKENS) as f:
        saved = json.load(f)
    if toks != saved:
        sys.stderr.write("resumed tokens %r differ from the saved %r\n" % (toks, saved))
        raise SystemExit(1)
    if done[5] != "length" or float(done[3]) >= 2000.0:
        sys.stderr.write("resume did not skip the prefill: DONE %s\n" % " ".join(done))
        raise SystemExit(1)
    print("ok resume: %d prompt tokens reused, no prefill, identical token" % resume)
else:
    resume, done, wall, err, toks = run({"MUSE_KV_SNAPSHOT": SNAP})
    print("resume", resume, "done", done, "wall %.2f s" % wall, "tokens", toks)
    print("stderr:", err.strip().splitlines()[-3:])
    with open(TOKENS, "w") as f:
        json.dump(toks, f)
    print("snapshot bytes", os.path.getsize(SNAP) if os.path.exists(SNAP) else 0)
