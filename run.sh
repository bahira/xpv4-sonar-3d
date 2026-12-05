#!/usr/bin/env bash
set -e
cd /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-sonar-3d
echo "== ASAN smoke =="
gcc -O1 -g -march=native -fsanitize=address,undefined -fopenmp xp_sonar_3d.c -o /tmp/sn_asan -lm
/tmp/sn_asan smoke; echo "exit=$?"
echo "== -O3 full, beta=6 =="
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_sonar_3d.c -o /tmp/sn_rel -lm
/tmp/sn_rel; echo "exit=$?"
echo "== -O3 full, beta=10 =="
BETA=10 /tmp/sn_rel; echo "exit=$?"
