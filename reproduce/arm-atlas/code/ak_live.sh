#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH="$PWD/lib"
flags=(-DCUSTOM_DOT)
if [[ $(uname -s) = Darwin ]]; then
    # Link this private CPU backend with all the other pinned release libraries.
    export MATCHED=1
else
    flags+=(-DWITH_Q6 -Wl,--export-dynamic-symbol=ggml_vec_dot_q4_K_q8_K -Wl,--export-dynamic-symbol=ggml_vec_dot_q6_K_q8_K -Wl,--export-dynamic-symbol=ggml_vec_dot_iq4_xs_q8_K)
fi
pick=$(python3 kit/code/choose_kernel.py raw/ak-train.csv)
echo "$pick" >&2
case "$pick" in
    ag*) kind=0 ;;
    wide*) kind=1 ;;
    sdot*) kind=2 ;;
    *) exit 2 ;;
esac
d=0; two=0
case "$pick" in
    *_p1) d=1 ;;
    *_p2) d=2 ;;
    *_two) two=1 ;;
esac
bash kit/code/build.sh live
cp bin/live bin/stock
bash kit/code/build.sh live "${flags[@]}" -DPREVIOUS
cp bin/live bin/previous
bash kit/code/build.sh live "${flags[@]}" -DATLAS_KIND=$kind -DATLAS_DISTANCE=$d -DATLAS_TWO=$two
cp bin/live bin/tuned
python3 kit/code/live.py stock previous tuned >raw/ak-live.csv
tail -1 raw/ak-live.csv
