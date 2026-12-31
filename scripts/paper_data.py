import hashlib, json, os, tempfile
from pathlib import Path

def lines(path):
    with Path(path).open() as f:
        for line in f:
            yield json.loads(line)

def atomic(path, chunks):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            for data in chunks:
                f.write(data)
            f.close()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)

def dump(path, obj):
    atomic(path, [json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False).encode()])

def jsonl(path, rows):
    atomic(path, ((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in rows))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def valid_text(text):
    return isinstance(text, str) and bool(text.strip()) and not any(
        s in text for s in ("<|", "<think>", "</think>", "<tool_", "</tool_"))
