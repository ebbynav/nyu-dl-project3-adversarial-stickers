#!/bin/bash
# Submit every job in a job list (default scripts/hpc/jobs.txt; JOBS=scripts/hpc/jobs_eval.txt for evaluation) that
# has no exit code yet and is not queued. A job named "prep" goes first and every other job waits for it to succeed
# (afterok), so the dataset cache and model weights are built once. Cloud nodes sometimes fail to boot and Slurm
# cancels the job: run this again to retry. A job that ran and failed has an exit code: delete
# runs/hpc/NAME.exit_code to rerun it. Optional argument: a regex; only matching job names are submitted.
# TIME=HH:MM:SS overrides the time limit of job.sbatch.
cd "$(dirname "$0")/../.."
JOBS=${JOBS:-scripts/hpc/jobs.txt}
PAT=${1:-.}
queued=$(squeue --me -h -o "%i %j")
submit() {  # submit <name> <command> [dependency]
    sbatch --parsable --job-name="$1" ${TIME:+--time=$TIME} ${3:+--dependency=afterok:$3} scripts/hpc/job.sbatch "$2"
}
prep_id=""
if grep -q '^prep|' "$JOBS" && [ ! -f runs/hpc/prep.exit_code ]; then
    prep_id=$(awk '$2 == "prep" {print $1}' <<<"$queued" | head -1)
    if [ -z "$prep_id" ]; then
        prep_id=$(submit prep "$(grep '^prep|' "$JOBS" | cut -d'|' -f2-)")
        echo "submit prep: $prep_id"
    fi
fi
while IFS='|' read -r name cmd; do
    if [ -z "$name" ] || [ "${name:0:1}" = "#" ] || [ "$name" = prep ]; then continue; fi
    grep -qE "$PAT" <<<"$name" || continue
    [ -f "runs/hpc/$name.exit_code" ] && continue
    awk '{print $2}' <<<"$queued" | grep -qx "$name" && continue
    echo "submit $name: $(submit "$name" "$cmd" "$prep_id")"
done < "$JOBS"
