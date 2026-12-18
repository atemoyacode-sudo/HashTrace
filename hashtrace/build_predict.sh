#!/bin/bash
set -eu
cd "$(dirname "$0")"
clang++ -O3 -std=c++17 -Wall -Wextra -DACCELERATE_NEW_LAPACK -framework Accelerate -dynamiclib predict.cpp -o predict.tmp.dylib
mv predict.tmp.dylib predict.dylib
