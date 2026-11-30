#!/bin/bash
# Progress of the running TOGL / GFL experiments, from the files they write (and squeue for job states).
#   ./progress.sh        print once
#   ./progress.sh -w     refresh every 10 s (Ctrl-C to stop)
cd "$(dirname "$0")" || exit 1

bar() {  # bar LABEL DONE TOTAL
  local label=$1 done=$2 total=$3 width=30
  ((done > total)) && done=$total
  local fill=$((total ? done * width / total : 0))
  local pct=$((total ? done * 100 / total : 0))
  printf "  %-34s [%s%s] %3d%%  %d/%d\n" "$label" \
    "$(printf '%*s' "$fill" '' | tr ' ' '#')" "$(printf '%*s' $((width - fill)) '' | tr ' ' '.')" "$pct" "$done" "$total"
}

count() { ls $1 2>/dev/null | wc -l; }

show() {
  echo "TOGL / GFL experiments  $(date '+%H:%M:%S')"
  echo
  echo "Symmetrised TOGL rerun (8 models x 15 runs + 15 map exports)"
  for v in togl_sym togl_fm_sym; do
    name=$([ $v = togl_sym ] && echo composition || echo Virchow2)
    runs=$(ls out/$v/preds 2>/dev/null | grep -vc '^gfl')
    exp=$(ls out/$v/models 2>/dev/null | grep -Ec '^togl(_regstrong|_regv2)?_r0_f')
    bar "$name: training runs" "$runs" 120
    bar "$name: map exports" "$exp" 15
  done
  echo
  echo "GFL diagram readout (2 models x 15 runs + 5 map exports)"
  for v in togl_sym togl_fm_sym; do
    name=$([ $v = togl_sym ] && echo composition || echo Virchow2)
    bar "$name: training runs" "$(ls out/$v/preds 2>/dev/null | grep -Ec '^gfl(_values)?_r')" 30
    bar "$name: map exports" "$(ls out/$v/models 2>/dev/null | grep -c '^gfl_r0_f')" 5
  done
  echo
  echo "GFL with H1, enclosed regions (2 models x 15 runs + 5 map exports)"
  for v in togl_sym togl_fm_sym; do
    name=$([ $v = togl_sym ] && echo composition || echo Virchow2)
    bar "$name: training runs" "$(ls out/$v/preds 2>/dev/null | grep -Ec '^gfl_h(01|1)_')" 30
    bar "$name: map exports" "$(ls out/$v/models 2>/dev/null | grep -c '^gfl_h01_r0_f')" 5
  done
  echo
  echo "Post-processing"
  ev=0
  for v in togl_sym togl_fm_sym; do grep -q '"gfl_h01"' out/$v/results.json 2>/dev/null && ev=$((ev + 1)); done
  bar "eval (with H1 GFL)" "$ev" 2
  dm=0; [ -f out/togl_domain_metrics_sym.csv ] && grep -q ',gfl,' out/togl_domain_metrics_sym.csv && dm=1
  bar "domain metrics (with GFL)" "$dm" 1
  rd=0; ls out/togl_fm_sym/viewer/*/fm_gflh1_h1_0.png >/dev/null 2>&1 && rd=1
  bar "viewer render (with H1 GFL)" "$rd" 1
  echo
  echo "Slurm jobs (running / pending tasks)"
  # default squeue columns here: JOBID PARTITION NAME STATE ...; a pending array shows as 123_[a-b]
  local q
  q=$(squeue -h -u "$USER" 2>/dev/null)
  if [ -z "$q" ]; then
    echo "  none"
  else
    echo "$q" | awk '{
        n = 1
        if (match($1, /\[[0-9]+-[0-9]+/)) { split(substr($1, RSTART + 1, RLENGTH - 1), r, "-"); n = r[2] - r[1] + 1 }
        c[$3 " " $4] += n
      } END { for (k in c) { split(k, a, " "); printf "  %-22s %-8s %d\n", a[1], a[2], c[k] } }' | sort
  fi
  return 0
}

if [ "$1" = "-w" ]; then
  while true; do clear; show; sleep 10; done
else
  show
fi
