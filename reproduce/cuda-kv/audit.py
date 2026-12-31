"""Compile one sm_120 cubin and inspect that exact image before loading it."""
from collections import Counter
import hashlib
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
KERNELS = {"kv_scores", "kv_attend4", "kv_attend8", "kv_repeat"}
PTX = set("""
abs add addc and atom bar barrier bfe bfi bfind bra brev clz cnot cvt
cvta exit funnel ld ldu lop3 mad madc max membar min mov mul neg not or popc
prmt red ret sad selp set setp shf shfl shl shr slct st sub subc vote xor
""".split())
SASS = set("""
ATOM ATOMG ATOMS B2R BAR BMOV BMSK BRA BREAK BREV BRX BRXU BSSY BSYNC
CCTL CCTLL CREDUX CS2R CS2UR DEPBAR ELECT EXIT FENCE FLO I2I I2IP
IABS IADD IADD3 IADD32I IMAD IMNMX IMUL IMUL32I ISCADD ISCADD32I ISETP
JMP JMX JMXU LD LDC LDCU LDG LDGDEPBAR LDL LDS LEA LOP LOP3 LOP32I
MEMBAR MOV MOV32I MOV64IUR MOVM NOP P2R PLOP3 POPC PRMT PSETP R2P R2UR
RED REDG REDS REDUX RET S2R S2UR SEL SGXT SHF SHFL SHL SHR ST STG STL
STS SYNCS SYNCSU UBMSK UBREV UI2I UI2IP UIABS UIADD3 UIMAD UIMNMX UISETP
ULEA ULDC ULOP ULOP3 ULOP32I UMOV UP2UR UPLOP3 UPOPC UPRMT UPSETP UR2UP
USEL USGXT USHF USHL USHR USYNCS UVIADD UVIMNMX VIADD VIADDMNMX VIMNMX
VIMNMX3 VOTE VOTEU WARPSYNC YIELD
""".split())
REAL = re.compile(r"\.(?:f(?:16|32|64)|bf16|tf32|e[245]m[123])(?:x[24])?(?:\b|$)", re.I)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect_ptx(text):
    text = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
    require(re.search(r"(?m)^\s*\.target\s+sm_120\b", text), "expected sm_120 PTX")
    entries = re.findall(r"\.entry\s+(\w+)", text)
    require(len(entries) == len(KERNELS) and set(entries) == KERNELS, "unexpected PTX entries")
    require(not REAL.search(text), "non-integer PTX type")
    ops = Counter()
    for line in text.splitlines():
        # NVCC and Clang emit one instruction per line. Reject combined statements.
        line = line.strip()
        if not line or line.endswith(":") or line.startswith((".", "{", "}", ")")):
            continue
        line = re.sub(r"^@!?%[\w$]+\s+", "", line)
        op = line.split()[0].split(".")[0].rstrip(";")
        require(op in PTX and line.count(";") == 1 and line.endswith(";"), "PTX: " + line)
        ops[op] += 1
    require(ops["ret"] >= len(KERNELS) and ops["shfl"] and ops["ld"] and ops["st"], "incomplete PTX")
    return sum(ops.values())


def inspect_sass(text):
    counts, exits = {}, set()
    name = None
    for line in text.splitlines():
        fn = re.match(r"\s*Function\s*:\s*(\S+)", line)
        if fn:
            name = fn[1]
            require(name in KERNELS and name not in counts, "unexpected SASS entry " + name)
            counts[name] = 0
            continue
        ins = re.match(r"\s*/\*([0-9a-fA-F]+)\*/\s*(.*)", line)
        if not ins:
            require(";" not in line, "unparsed SASS: " + line)
            continue
        require(name and int(ins[1], 16) == 16 * counts[name], "gap in SASS at " + line)
        body = re.sub(r"^@!?U?P(?:T|\d+)\s+", "", ins[2])
        require(body.count(";") == 1, "invalid SASS: " + line)
        op = body.split()[0].split(".")[0].rstrip(";")
        require(op in SASS and not REAL.search(body), "unapproved SASS: " + line)
        counts[name] += 1
        if op == "EXIT":
            exits.add(name)
    require(set(counts) == exits == KERNELS, "incomplete SASS")
    return counts


def compile_image(directory):
    source = HERE / "kv.cu"
    ptx, image = directory / "kv.ptx", directory / "kv.cubin"
    flags = ["nvcc", "-std=c++17", "-O3", "--gpu-architecture=compute_120", "--ptx"]
    subprocess.run([*flags, source, "-o", ptx], check=True)
    ptx_bytes = ptx.read_bytes()
    instructions = inspect_ptx(ptx_bytes.decode())
    subprocess.run(["ptxas", "-arch=sm_120", "-O3", ptx, "-o", image], check=True)
    require(ptx.read_bytes() == ptx_bytes, "PTX changed during assembly")
    cubin = image.read_bytes()
    sass = subprocess.check_output(["cuobjdump", "--dump-sass", image])
    counts = inspect_sass(sass.decode())
    require(image.read_bytes() == cubin, "cubin changed during inspection")
    return cubin, dict(source_sha256=digest(source.read_bytes()), ptx_sha256=digest(ptx_bytes),
                       ptx_instructions=instructions, cubin_sha256=digest(cubin),
                       sass_instructions=counts)
