"""Download pinned inputs into a fresh experiment directory. No global installation."""
import hashlib
from pathlib import Path
import subprocess as sp
import sys

ARM='https://huggingface.co/Arm/qwen3-0-6b-base-q4-k-m-llamacpp-raspberrypi5/resolve/d4fc9e60f94d73c6442dc8ca705c2965b1ead63e/'
LLAMA='https://github.com/ggml-org/llama.cpp/releases/download/b13467/llama-b13467-bin-'
HEAD='https://raw.githubusercontent.com/ggml-org/llama.cpp/ef5421c58de4dc8a16d43b920701f5e83589621c/'
ROOT=Path(__file__).resolve().parents[1]
def fetch(path,url,digest):
    p=Path(path)
    if not p.exists():
        sp.run(['curl','-fsSL','--retry','2','-o',str(p),url],check=True)
    with p.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
            raise ValueError(f'Unexpected SHA-256 for {p}')
    print('OK',p)

def engine(kind):
    if kind=='pi':
        platform='ubuntu-arm64'
        checksum='8fe3ef5bebca168c1748f295265d6daaffd39aeb616b2969dba690c8143280fe'
    else:
        platform='macos-arm64'
        checksum='222cafe2982f0f5b51a3337e1fc2b88d4f314cb67a0616746c043ef41032e522'
    fetch('runtime.tgz',LLAMA+platform+'.tar.gz',checksum)
    Path('lib').mkdir()
    sp.run(['tar','-xzf','runtime.tgz','-C','lib','--strip-components=1'],check=True)
    Path('include').mkdir(exist_ok=True)
    for line in (ROOT/'licenses/headers.sha256').read_text().splitlines():
        digest,h=line.split()
        fetch('include/'+h,HEAD+('' if h=='llama.h' else 'ggml/')+'include/'+h,digest)

if __name__=='__main__':
    kind=sys.argv[1]
    if kind not in ['mac','pi']:raise SystemExit('fetch.py mac|pi')
    engine(kind)
    fetch('arm.gguf',ARM+'Qwen__Qwen3-0.6B-Base_llamacpp_optimized.gguf?download=true',
          '81e83328f92f91e2a6f16fda8ec4da34be7cd704521300446d54eeed7e1e031a')
    if kind=='mac':
        fetch('original.gguf',ARM+'Qwen__Qwen3-0.6B-Base_llamacpp_original.gguf?download=true',
              'b434d3bbd8db3fb001c1a0177c56adefe74006436fd20d30082c26024ae0ea13')
