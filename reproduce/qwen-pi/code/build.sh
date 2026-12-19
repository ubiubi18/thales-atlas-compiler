#!/bin/bash
set -eu
case "$(uname -s)" in
  Linux) cxx=g++; libs=(-L"$PWD/lib" -Wl,-rpath,"$PWD/lib") ;;
  Darwin) cxx=clang++; libs=(-L"$LIB" -Wl,-rpath,"$LIB") ;;
esac
"$cxx" -std=c++17 -O3 -Wall -Wextra -Wno-deprecated-declarations -Iinclude "code/$1.cpp" "${libs[@]}" -lllama -lggml -lggml-base -lz -o "$1"
