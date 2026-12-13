"""Reassemble the original evidence ZIP and validate its SHA-256."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
out = root / "publication_closure_evidence_gpu_3b9ff84e954b.zip"
parts = sorted((root / "parts").glob("publication_closure_evidence.zip.part*"))
expected = 11447554
assert len(parts) == 30, "Missing evidence archive part"
h = hashlib.sha256()
tmp = out.with_suffix(".zip.tmp")
with tmp.open("wb") as f:
    for part in parts:
        b = part.read_bytes()
        h.update(b)
        f.write(b)
assert tmp.stat().st_size == expected
assert h.hexdigest() == "d89a97e6267d20cda3988815031439bce7ca00b91c940e36d498cca4cd624e7c"
tmp.replace(out)
print(out)
