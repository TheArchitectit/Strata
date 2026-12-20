"""Muse Glimmer engine benchmark. Run with the client service stopped; no HTTP server or client data.

python3 muse_bench.py EXE [EXE ...]
Append @1024,32768 to an executable to override its depth list. MUSE_MODEL is required; MUSE_BENCH_DEPTHS
optionally overrides the six default depths; MUSE_FLAGS overrides the engine flags (default
"--max-context 131072 --kv q8 --tier-hot 52 --chunk 256"); MUSE_SERVICE names an optional systemd service to stop
first, skipped when unset, inactive, or not permitted (a note is printed and the run continues). Each build loads once. Reports 128-token shallow decode, cold and
4,096-token-cached prompt processing, and prompt/decode timings through 65,536 tokens. Every request uses ignore_eos
so its requested token count is exact. Distinct first tokens prevent accidental prefix reuse in the cold cases.
Run twice and keep both outputs: single runs are noisy on a shared desktop. Candidate token IDs are compared
with the first build; a near-tie can differ, so the independent tool regression remains the quality gate.
"""
import os
import shlex
import subprocess
import sys
from pathlib import Path

WORK = Path(__file__).parent
SERVICE = os.environ.get("MUSE_SERVICE", "")
DEPTHS = tuple(int(x) for x in os.environ.get(
    "MUSE_BENCH_DEPTHS", "1024,4096,8192,16384,32768,65536").split(","))
FLAGS = shlex.split(os.environ.get("MUSE_FLAGS", "--max-context 131072 --kv q8 --tier-hot 52 --chunk 256"))


def stop_service():
    if not SERVICE:
        return
    try:
        active = subprocess.run(["systemctl", "is-active", SERVICE], capture_output=True, text=True).stdout.strip()
    except OSError as exc:
        print(f"note: cannot query {SERVICE} ({exc}); continuing", file=sys.stderr)
        return
    if active != "active":
        print(f"note: {SERVICE} is {active or 'not active'}; continuing", file=sys.stderr)
        return
    try:
        subprocess.run(["sudo", "-n", "systemctl", "stop", SERVICE], check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"note: could not stop {SERVICE} ({exc}); continuing", file=sys.stderr)


class Engine:
    def __init__(self, exe, model):
        self.exe = exe
        self.p = subprocess.Popen([exe, "--serve", "--model", model, *FLAGS],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        ready = self.p.stdout.readline()
        if not ready.startswith("READY "):
            raise RuntimeError(ready)

    def gen(self, ids, n):
        self.p.stdin.write(f"GEN {n} temperature=0 ignore_eos=1 {','.join(map(str, ids))}\n")
        self.p.stdin.flush()
        toks, progress = [], []
        for line in self.p.stdout:
            f = line.split()
            if f[0] == "ERR":
                raise RuntimeError(line)
            if f[0] == "PP":
                progress.append(int(f[1]))
            elif f[0] == "T":
                toks.append(int(f[1]))
            elif f[0] == "DONE":
                if f[5] != "length" or len(toks) != n:
                    raise RuntimeError(line)
                return toks, float(f[3]), float(f[4]), progress
        raise RuntimeError("engine ended")

    def close(self):
        self.p.stdin.write("QUIT\n")
        self.p.stdin.close()
        self.p.wait(timeout=180)


def result(label, case, size, generated, prompt_ms, decode_ms):
    print(f"RESULT {label} {case} size={size} generated={generated} "
          f"prompt_tps={size / (prompt_ms / 1000):.2f} decode_tps={generated / (decode_ms / 1000):.2f} "
          f"prompt_ms={prompt_ms:.1f} decode_ms={decode_ms:.1f}", flush=True)


def compare(label, case, toks, expected):
    if case in expected:
        same = sum(a == b for a, b in zip(toks, expected[case]))
        print(f"MATCH {label} {case} {same}/{len(toks)}", flush=True)
    else:
        expected[case] = toks


def main():
    stop_service()
    model = os.environ.get("MUSE_MODEL")
    if not model:
        sys.exit("MUSE_MODEL must point at the model GGUF")
    specs = []
    for arg in sys.argv[1:]:
        exe, sep, depth_arg = arg.rpartition("@")
        if sep:
            depths = tuple(int(x) for x in depth_arg.split(","))
        else:
            exe, depths = arg, DEPTHS
        specs.append((exe, depths))
    if not specs:
        sys.exit("usage: muse_bench.py EXE[@DEPTH,...] [EXE ...]  (MUSE_MODEL set)")
    expected = {}
    for exe, depths in specs:
        label = Path(exe).parent.name
        e = Engine(exe, model)
        try:
            ids = [199999] + [(j * 131 + 13) % 201000 for j in range(15)]
            toks, prompt_ms, decode_ms, _ = e.gen(ids, 128)
            result(label, "shallow", len(ids), len(toks), prompt_ms, decode_ms)
            compare(label, "shallow", toks, expected)

            # The warm request differs at token 4096. One PP row at the full length therefore proves that exactly
            # the 4,096-token prefix was reused and only the 128-token suffix was processed.
            prefix = [200100] + [(j * 17 + 101) % 201000 for j in range(4095)]
            cold_ids = prefix + [(j * 29 + 7) % 201000 for j in range(128)]
            warm_ids = prefix + [(j * 29 + 8) % 201000 for j in range(128)]
            toks, prompt_ms, decode_ms, progress = e.gen(cold_ids, 1)
            if not progress or progress[0] != 256:
                raise RuntimeError(f"cold prefix request unexpectedly reused cache: {progress}")
            result(label, "cache-cold", len(cold_ids), len(toks), prompt_ms, decode_ms)
            toks, prompt_ms, decode_ms, progress = e.gen(warm_ids, 1)
            if progress != [len(warm_ids)]:
                raise RuntimeError(f"warm prefix request did not reuse exactly 4096 tokens: {progress}")
            print(f"RESULT {label} cache-warm-4096 size={len(warm_ids)} generated={len(toks)} "
                  f"prompt_tps={128 / (prompt_ms / 1000):.2f} decode_tps={1 / (decode_ms / 1000):.2f} "
                  f"prompt_ms={prompt_ms:.1f} decode_ms={decode_ms:.1f}", flush=True)

            for i, size in enumerate(depths):
                i = DEPTHS.index(size) if size in DEPTHS else i
                ids = [200000 + i] + [(i * 7919 + j * 131 + 13) % 201000 for j in range(size - 1)]
                _, prompt_ms, _, progress = e.gen(ids, 1)
                if not progress or progress[0] != min(256, size):
                    raise RuntimeError(f"cold depth {size} unexpectedly reused cache: {progress}")
                # The cache contains the prompt plus one generated token. Repeating the original prompt rewinds to
                # size-1 and processes just its last token, then decodes 128 tokens from the same starting point.
                toks, _, decode_ms, progress = e.gen(ids, 128)
                if progress != [size]:
                    raise RuntimeError(f"decode depth {size} did not reuse size-1 prompt tokens: {progress}")
                result(label, f"depth-{size}", size, len(toks), prompt_ms, decode_ms)
                compare(label, f"depth-{size}", toks, expected)
        finally:
            e.close()


if __name__ == "__main__":
    main()
