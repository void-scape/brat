./dev.sh
ASAN_OPTIONS=detect_odr_violation=0 gf2 -ex 'start' build/main
