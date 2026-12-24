"""Isolated decord video frame decoder subprocess helper."""
import io
import json
import sys

import numpy as np
from decord import VideoReader, cpu

if __name__ == "__main__":
    d = json.loads(sys.stdin.read())
    vr = VideoReader(d["path"], ctx=cpu(0), num_threads=1)
    ids = d["indices"]
    assert all(0 <= i < len(vr) for i in ids)
    if d["mode"] == "batch":
        arr = vr.get_batch(ids).asnumpy()
    else:
        chosen = {}
        wanted = set(ids)
        vr.seek(0)
        for i in range(max(ids) + 1):
            frame = vr.next()
            if i in wanted:
                chosen[i] = frame.asnumpy()
        assert set(chosen) == wanted
        arr = np.stack([chosen[i] for i in ids])
    buffer = io.BytesIO()
    np.save(buffer, arr, allow_pickle=False)
    sys.stdout.buffer.write(buffer.getvalue())
    sys.stdout.buffer.flush()
