#/bin/bash

set -e

./release.sh
perf stat -e cycles,instructions,cache-misses build/main
ffmpeg -y -i build/test.pam build/test.png > /dev/null 2>&1
