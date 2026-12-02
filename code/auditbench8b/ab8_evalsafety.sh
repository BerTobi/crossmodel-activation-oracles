#!/usr/bin/env bash
# Safety net for an AuditBench test pod: stop the pod 45 minutes after ab8_evalrun.sh ends unless /workspace/ab8/COLLECTED
# exists, and in any case CAP_MIN minutes after this script starts (default 180). Results stay on /workspace after a stop.
S=/workspace/ab8/status; CAP_MIN=${1:-180}; MARK=${2:-EVALRUN_DONE}; T0=$(date +%s)  # MARK: status line that ends the run
mkdir -p /workspace/ab8
stop_pod() {
  echo "safety net: stopping pod ($1) $(date -u +%H:%M:%SZ)" >> $S
  export RUNPOD_API_KEY=$(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_API_KEY=' | cut -d= -f2-)
  ID=$(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_POD_ID=' | cut -d= -f2-)
  runpodctl stop pod $ID >> /workspace/ab8/safety.log 2>&1 || runpodctl pod stop $ID >> /workspace/ab8/safety.log 2>&1
  exit 0
}
echo "safety net started: cap $CAP_MIN min $(date -u +%H:%M:%SZ)" >> $S
until grep -q "$MARK" $S 2>/dev/null; do
  sleep 60
  [ $(( $(date +%s) - T0 )) -gt $(( CAP_MIN * 60 )) ] && { rm -f /workspace/hf_token; stop_pod "time cap"; }
done
rm -f /workspace/hf_token
echo "safety net armed: stop in 45 min unless collected $(date -u +%H:%M:%SZ)" >> $S
for i in $(seq 45); do
  sleep 60
  [ -f /workspace/ab8/COLLECTED ] && exit 0
  [ $(( $(date +%s) - T0 )) -gt $(( CAP_MIN * 60 )) ] && stop_pod "time cap"
done
[ -f /workspace/ab8/COLLECTED ] || stop_pod "45 min after the run"
