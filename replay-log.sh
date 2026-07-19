#!/bin/bash
# paced replay of the real harness run log (wezterm never paints burst tails)
tail -n 500 "${1:-results/run-main.log}" | while IFS= read -r line; do
  printf '%s\n' "$line"
  sleep 0.05
done
