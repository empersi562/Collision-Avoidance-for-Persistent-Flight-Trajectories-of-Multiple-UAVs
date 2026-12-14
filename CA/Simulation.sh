#!/usr/bin/env bash
# Batch runner: every fleet size found in Inputs/ x every takeoff interval.
#
#   ./Simulation.sh                 # intervals 0 5 10, all SimRun sheets
#   INTERVALS="0" ./Simulation.sh   # only simultaneous takeoff
#   SIM_RUN="1-10" ./Simulation.sh  # only the first 10 SimRun sheets of each file
#
# For each Inputs/sequences/UAVs<N>_GRID<G>_..._sequences.xlsx it runs Retime,
# Dodge and Exchange with the matching Inputs/waypoints/UAVs<N>_GRID<G>_waypoints.xlsx
# and writes Results/launch_<T>s/<N>_UAV_Results_<T>s_interval.xlsx.
# An existing workbook is never overwritten (a _v2, _v3 ... copy is written).
set -euo pipefail
cd "$(dirname "$0")"

INTERVALS="${INTERVALS:-0 5 10}"
WORKERS="${WORKERS:-$(( $(nproc 2>/dev/null || echo 2) - 1 ))}"
(( WORKERS < 1 )) && WORKERS=1

for seq in Inputs/sequences/UAVs*_sequences.xlsx; do
  n=$(basename "$seq" | sed -E 's/^UAVs([0-9]+)_GRID([0-9]+).*/\1/')
  g=$(basename "$seq" | sed -E 's/^UAVs([0-9]+)_GRID([0-9]+).*/\2/')
  wp="Inputs/waypoints/UAVs${n}_GRID${g}_waypoints.xlsx"
  [[ -f "$wp" ]] || { echo "skip $seq: no $wp"; continue; }
  for t in $INTERVALS; do
    mkdir -p "Results/launch_${t}s"
    echo "=== ${n} UAVs, ${t} s takeoff interval ==="
    python run_simulations.py \
      --sequence_files "$seq" --reward_files "$wp" \
      --launch_interval "$t" --workers "$WORKERS" \
      ${SIM_RUN:+--sim_run "$SIM_RUN"} \
      --output "Results/launch_${t}s/${n}_UAV_Results_${t}s_interval.xlsx"
  done
done

python make_plots.py
