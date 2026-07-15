#/bin/bash

set -e

./release.sh
./build/main
ffmpeg -y -i build/test.pam build/test.png > /dev/null 2>&1
