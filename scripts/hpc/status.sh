#!/bin/bash
# Queue state, then each job's exit code and the last line of its log.
cd "$(dirname "$0")/../.."
squeue --me -o "%.10i %.16j %.9T %.10M %.10l %R"
for log in runs/hpc/*.log; do
    [ -f "$log" ] || continue
    n=$(basename "$log" .log)
    echo "[$n] exit=$(cat "runs/hpc/$n.exit_code" 2>/dev/null || echo -) patches_saved=$(grep -c '^saved ' "$log")"
    grep -v -i warning "$log" | tail -n 1
done
