#!/bin/sh
# Repeats the main comparison, the equal-knowledge test, the parts test, the pool-only test and the check of published code.
# One photo set takes one to three hours on two processor cores.
set -e
export OMP_NUM_THREADS=1
run() { # name, first seed
  [ -d "vectors/$1" ] || { echo "vectors/$1 is missing, see README"; return 0; }
  python -m wordscout.search "vectors/$1" "results/$1_main.json"  --first-seed "$2"
  python -m wordscout.search "vectors/$1" "results/$1_equal.json" --first-seed "$2" --experiment equal
  python -m wordscout.search "vectors/$1" "results/$1_parts.json" --first-seed "$2" --experiment parts
  python -m wordscout.search "vectors/$1" "results/$1_pool.json"  --first-seed "$2" --average pool
  python -m wordscout.search "vectors/$1" "results/$1_code.json"  --first-seed "$2" --experiment code
  python -m wordscout.statistics "results/$1_main.json"
  python -m wordscout.diagnosis "vectors/$1" "results/$1_main.json"
}
run PlantCity 5000
run PlantWild 5100
run PlantDoc  5200
run PlantWild-Fruit 7100
run PlantWild-Field 7200
