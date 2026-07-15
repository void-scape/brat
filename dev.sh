cc -std=c99 -Wextra -Wall -pedantic -Wno-unused-result -Wno-unused-function -march=native -g -fsanitize=address src/brat.c -DDEBUG -lX11 -lm -o build/main
