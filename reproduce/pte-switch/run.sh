#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
file="$(realpath "${1:-gates.bf16}")"
check_backing() {
    local digest
    digest="$(sha256sum "$file" | cut -d ' ' -f1)"
    [[ "$digest" == b39561f7971b83172d4a57bb404b26f3c2bbba55da6c87ab069fac847fb6816e ]] || { echo "Wrong Qwen backing" >&2; exit 1; }
    printf '%s\n' "$digest"
}
[[ "$(getconf PAGESIZE)" == 4096 ]] || { echo "Need 4096 byte pages"; exit 1; }
mkdir -p results generated
check_backing > results/before.sha256
{
    uname -smr
    getconf PAGESIZE
    cat /proc/sys/vm/max_map_count
    if [[ -r /proc/device-tree/model ]]; then tr -d '\000' </proc/device-tree/model; echo; fi
    if command -v vcgencmd >/dev/null; then vcgencmd get_throttled; vcgencmd measure_temp; fi
    cat /proc/loadavg | cut -d ' ' -f1-3
    g++ -dumpfullversion
} > results/host.txt
./ranks "$file" generated/ranks.bin 2>results/ranks.log
echo '791027e9d8882fd6f0919e17cdd6adcdefa9ab09cd78d37757525ffd240aa6ea  generated/ranks.bin' | sha256sum -c -
./pack generated/ranks.bin inputs/adapter_sql_json.pte inputs/adapter_style_math.pte generated > results/storage.csv 2>results/overlap.txt
cmp generated/joint.ij compressed/joint.ij
./pack unpack generated/ranks.bin compressed/joint.ij generated/sql_json.pte generated/style_math.pte
python3 code/compare.py inputs generated >results/verification.csv
./linux_bench "$file" generated/ranks.bin compressed/joint.ij inputs/adapter_sql_json.pte inputs/adapter_style_math.pte >results/native.log
check_backing > results/after.sha256
cmp results/before.sha256 results/after.sha256
{
    if command -v vcgencmd >/dev/null; then vcgencmd get_throttled; vcgencmd measure_temp; fi
    cat /proc/loadavg | cut -d ' ' -f1-3
} >>results/host.txt
python3 code/summary.py > results/decode.log
cat results/{ranks.log,storage.csv,native.log,decode.log,summary.csv,memory.csv,host.txt}
