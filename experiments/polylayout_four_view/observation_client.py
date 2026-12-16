"""Keep the legacy Torch CUDA frontend in its own interpreter and reuse its weights."""
import atexit
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys
import threading

_process = None
_lock = threading.Lock()


def _close():
    if _process is not None and _process.poll() is None:
        _process.stdin.close()
        _process.wait()


atexit.register(_close)


def observe(views, output, device, contract):
    from .observe import cached_observation, read_observation
    if device == "cpu":
        return read_observation(views, output, device, contract)
    cached = cached_observation(views, output, contract)
    if cached is not None:
        return cached
    task = dict(views=[{k:v[k] for k in ("image_path","center","camera_height_m","rotation")} for v in views],
                output=str(output), device=device, contract=contract)
    global _process
    with _lock:
        if _process is None or _process.poll() is not None:
            _process = subprocess.Popen([sys.executable,"-X","faulthandler","-u","-m",__spec__.name],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        _process.stdin.write(json.dumps(task, allow_nan=False) + "\n")
        _process.stdin.flush()
        reply = _process.stdout.readline()
    if not reply:
        raise RuntimeError("The isolated 1D inference process exited before returning an observation")
    result = json.loads(reply)
    if result.get("error"):
        raise RuntimeError(result["error"])
    return cached_observation(views, output, contract)


def main():
    # Initialize CUDA before importing the CPU geometry and optimization libraries.
    import torch
    torch.cuda.init()
    from .observe import read_observation
    for line in sys.stdin:
        task = json.loads(line)
        task["output"] = Path(task["output"])
        try:
            with redirect_stdout(sys.stderr):
                read_observation(**task)
            result = {"ok":True}
        except (OSError, ValueError, RuntimeError) as exc:
            result = {"error":repr(exc)}
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
