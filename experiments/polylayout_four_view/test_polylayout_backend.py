import io
import json
from pathlib import Path
import sys

from experiments.polylayout_four_view import polylayout_backend as backend


def test_engine_reaps_after_six_cold_requests_but_keeps_cache_hits():
    fixture = """
import json, os, sys
buffers = []
for line in sys.stdin:
    cached = json.loads(line)['cached']
    if not cached:
        buffers.append(bytearray(2 * 1024 * 1024))
    result = {'room': {'cache_hit': cached, 'pid': os.getpid(), 'buffers': len(buffers)}}
    print(json.dumps(result), flush=True)
"""
    # The response to the sixth cold request must arrive after the child is
    # gone. The next caller may immediately submit more work on the same pipe.
    class Replies(io.StringIO):
        def __init__(self):
            super().__init__()
            self.reaped = []

        def write(self, line):
            row = json.loads(line)["room"]
            if row["buffers"] == 6:
                self.reaped.append(not Path(f"/proc/{row['pid']}").exists())
            return super().write(line)

    pattern = [False, True]*5 + [False, True, False]
    requests = [json.dumps({"groups": {"room": [0, 1]}, "cached": cached})+"\n" for cached in pattern]
    replies = Replies()
    backend._serve_recycled([sys.executable, "-u", "-c", fixture], requests, replies)
    rows = [json.loads(line)["room"] for line in replies.getvalue().splitlines()]
    assert [row["cache_hit"] for row in rows] == pattern
    assert len(set(row["pid"] for row in rows[:11])) == 1
    assert rows[11]["pid"] != rows[10]["pid"]
    assert rows[-1]["buffers"] == 1
    assert replies.reaped == [True]
    assert all(not Path(f"/proc/{row['pid']}").exists() for row in rows)


def test_changed_geometry_cannot_use_release_cache(tmp_path, monkeypatch):
    path = Path(backend.__file__)
    assert backend._contract_file_digest(path) == "1daa36060f3153dfa2f22ed90bfbdb6a2817d08602caeb5a0a2034872f2af169"
    altered = tmp_path / path.name
    altered.write_text(path.read_text().replace("floor, ceiling = float(low", "floor, ceiling = 1 + float(low"))
    monkeypatch.setattr(backend, "__file__", str(altered))
    assert backend._contract_file_digest(altered) == backend._digest(altered)
