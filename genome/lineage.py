import hashlib
import json
from pathlib import Path

def checkpoint_digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(f)

def _digest(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1048576), b''):
        h.update(chunk)
    return h.hexdigest()

def write_record(path, record):
    """Create a new record without overwriting an existing one."""
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(record, f, sort_keys=True, indent=2)
