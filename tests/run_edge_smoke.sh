#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fw=firmware/ESP32_10_RealTime_AI
model=artifacts/deployment/random_forest/fall_rf_v1.bin
printf '%s  %s\n' '1a6c6a587cd9931cf09fb5968c0d008038fc4961e23387204fa66987d5d68ab6' "$model" | sha256sum -c -
cc -std=c11 -O2 -c "$fw/fall_rf_runtime.c" -o "$work/rf.o"
c++ -std=c++11 -O2 -ffp-contract=off -I"$fw" tests/edge_smoke.cpp "$work/rf.o" -o "$work/smoke"
"$work/smoke" "$model"
