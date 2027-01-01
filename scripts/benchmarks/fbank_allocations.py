"""Count heap allocations within one warmed measured_embed on macOS."""

import os
import re
import subprocess
import sys


def allocations(events):
    blocks = {}
    count = volume = live = peak = 0
    for line in events:
        if line.startswith(b"FREE "):
            address = line.split(b":", 1)[0].split()[1]
            live -= blocks.pop(address, 0)
        if not line.startswith(b"ALLOC ") or b"measured_embed" not in line:
            continue
        event = re.match(rb"ALLOC (0x\w+).*?size=(\d+)", line)
        if event is None:
            raise ValueError("Unrecognized malloc_history record")
        size = int(event[2])
        blocks[event[1]] = size
        count += 1
        volume += size
        live += size
        peak = max(peak, live)
    if not count:
        raise ValueError("No measured_embed events found. Check symbols and profiler permissions.")
    return count, volume, peak, live


def profile(binary):
    env = dict(os.environ, PROFILE_ALLOC="1", MallocStackLogging="full",
               MallocStackLoggingNoCompact="1")
    with subprocess.Popen([binary], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as model:
        if not model.stdout.readline():
            raise RuntimeError("Benchmark exited before profiling")
        try:
            cmd = ["malloc_history", str(model.pid), "-allEvents", "-noContent", "-q"]
            with subprocess.Popen(cmd, stdout=subprocess.PIPE) as history:
                results = allocations(history.stdout)
                if history.wait():
                    raise RuntimeError("malloc_history failed")
        finally:
            model.communicate(b"\n")
        if model.returncode:
            raise RuntimeError("Benchmark failed")
        return results


if __name__ == "__main__":
    print("binary allocations bytes peak_live_bytes remaining_bytes")
    for path in sys.argv[1:]:
        print(path, *profile(path))
