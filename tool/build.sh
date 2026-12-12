#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp ./.trellisray.XXXXXX)
trap 'rm -f "$tmp"' EXIT
"${CXX:-g++}" -std=c++17 -O3 -march=native -DNDEBUG -pthread main.cpp -o "$tmp"
chmod +x "$tmp"
mv -f "$tmp" trellisray
