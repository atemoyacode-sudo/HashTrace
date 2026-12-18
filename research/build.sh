#!/bin/bash
set -eu
cd "$(dirname "$0")"
opts=(-O3 -std=c++17 -Wall -Wextra -DACCELERATE_NEW_LAPACK -framework Accelerate)
for src in shape_probe shape_short; do
  clang++ "${opts[@]}" "$src.cpp" -o "$src.tmp"
  mv "$src.tmp" "$src"
done
for src in match gram_stats; do
  clang++ -O3 -Wall -std=c++17 "$src.cpp" -o "$src.tmp"
  mv "$src.tmp" "$src"
done
for src in stream history calibrated adaptive; do
  clang++ "${opts[@]}" -dynamiclib "$src.cpp" -o "$src.tmp.dylib"
  mv "$src.tmp.dylib" "$src.dylib"
done
clang++ "${opts[@]}" -DWINDOW_ADAPT -dynamiclib calibrated.cpp -o adaptmix.tmp.dylib
mv adaptmix.tmp.dylib adaptmix.dylib
./build_predict.sh
