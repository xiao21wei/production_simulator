#!/usr/bin/env bash
# Poll datasets resume until DONE, append progress to log file.
set -euo pipefail
LOG="${1:-/data/jiangyy/FJSP/DRL-LNS/save/resume_monitor.log}"
INTERVAL="${2:-300}"
cd /data/jiangyy/FJSP/DRL-LNS

progress() {
  python3 - <<'PY'
import pandas as pd, glob, os, time, subprocess
base='save/ml_lns_results_datasets_w111_t300_'
parts=[]
for name in ['only','budget','safe','parallel','random_safe']:
    xs=sorted(glob.glob(base+name+'/ml_lns_*.xlsx'))
    if xs:
        df=pd.read_excel(xs[-1])
        mt=time.strftime('%H:%M:%S', time.localtime(os.path.getmtime(xs[-1])))
        parts.append(f'{name}={len(df)}/370@{mt}')
    else:
        parts.append(f'{name}=0/370')
running=subprocess.getoutput("pgrep -cf 'run_ml_lns.py' || true").strip()
print(time.strftime('%Y-%m-%d %H:%M:%S'), '|', ' | '.join(parts), '| workers='+running)
PY
}

echo "=== monitor start $(date) ===" >> "$LOG"
while true; do
  progress >> "$LOG"
  if ! pgrep -f "run_datasets_t300_resume.sh" >/dev/null 2>&1; then
    echo "=== resume shell exited $(date) ===" >> "$LOG"
    break
  fi
  sleep "$INTERVAL"
done

if grep -q "DONE" /data/jiangyy/.cursor/projects/data-jiangyy-FJSP/terminals/958673.txt 2>/dev/null; then
  echo "=== DONE in terminal log ===" >> "$LOG"
fi
LATEST=$(ls -t save/unified_benchmark_report_datasets_full_*.txt 2>/dev/null | head -1 || true)
echo "=== latest report: ${LATEST:-none} $(date) ===" >> "$LOG"
[ -n "$LATEST" ] && tail -20 "$LATEST" >> "$LOG"
