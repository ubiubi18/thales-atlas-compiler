#!/bin/zsh
set -eu
cd "${0:A:h}"
export PYTHONDONTWRITEBYTECODE=1
if [[ ! -x ./compact ]]; then
    clang++ -DTAC_EXACT -O3 -std=c++17 -framework Accelerate -lz src/compact.cpp -o compact
fi
printf 'English story opening [One sunny day] > '
IFS= read -r prompt || prompt=''
python3 demo.py -- "${prompt:-One sunny day}"
