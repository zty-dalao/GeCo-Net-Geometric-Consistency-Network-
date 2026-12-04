"""Atomic checkpoint writes: an interrupted write cannot truncate the last good file."""
import os
from pathlib import Path
import torch


def atomic_torch_save(value, path):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with tmp.open('wb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
