#!/bin/bash
# Runs the experiment scripts one after another, in the right order
# - bash run_all.sh             run everything from the start
# - bash run_all.sh 03_t2i.py   start from this script (use after a stop)
# - stops at the first error
# - prints how long each script took
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}

steps=(
  #00_checks.py
  #01_predict.py
  #01_baseline.py
  01b_gender_why.py
  01c_fairness_criteria.py
  01d_linked_errors.py
  02_detectors.py
  02b_detectors_results.py
  03_t2i.py
  03b_t2i_results.py
  03c_no_face.py
  04a_landmarks.py
  04_shifts.py
  04c_shifts_results.py
  04b_zoom.py
  04d_context.py
  04e_expand.py
  05_fgsm.py
  05b_fgsm_results.py
  05c_fgsm_pipeline.py
  06_audit.py
)

go=0
[ -z "$1" ] && go=1
for s in "${steps[@]}"; do
  [ "$s" = "$1" ] && go=1
  [ $go = 0 ] && continue
  echo "=== $s"
  t=$(date +%s)
  extra=""; [ "$s" = 03c_no_face.py ] && extra="mr bean cartoon 1.jpeg"
  $PY "experiments/$s" ${extra:+"$extra"} || { echo "stopped at $s"; exit 1; }
  echo "--- $s took $(( $(date +%s) - t ))s"
done
echo "all done"
