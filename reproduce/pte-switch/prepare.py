"""Generate the read-only, eight-layer BF16 input locally from pinned weight ranges."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys
dest=Path("gates.bf16")
if dest.exists():
    raise FileExistsError("Use a fresh directory or a previously verified backing file")
subprocess.run([sys.executable,"code/fetch_weights.py"],check=True)
with dest.open("xb") as out:
    for layer in (12,15,18,21,24,27,30,33):
        with Path(f"inputs/gate_{layer}.bin").open("rb") as f:
            shutil.copyfileobj(f,out)
with dest.open("rb") as f:
    if hashlib.file_digest(f,"sha256").hexdigest()!="b39561f7971b83172d4a57bb404b26f3c2bbba55da6c87ab069fac847fb6816e":
        raise ValueError("combined digest mismatch")
dest.chmod(0o400)
