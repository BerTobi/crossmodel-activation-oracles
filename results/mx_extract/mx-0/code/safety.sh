#!/usr/bin/env bash
# Safety net: if nobody has collected the results 60 minutes after this worker finished, stop the pod (the volume and
# everything under /workspace are kept; GPU billing ends). Does nothing if the pod is terminated earlier by hand.
S=/workspace/mx/status
until grep -q "BOOT_DONE\|BOOT ABORT" $S 2>/dev/null; do sleep 60; done
echo "safety net armed: stop in 60 min unless collected $(date -u +%H:%M:%SZ)" >> $S
sleep 3600
[ -f /workspace/mx/COLLECTED ] && exit 0
export RUNPOD_API_KEY=$(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_API_KEY=' | cut -d= -f2-)
ID=$(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_POD_ID=' | cut -d= -f2-)
echo "safety net: stopping pod $ID $(date -u +%H:%M:%SZ)" >> $S
runpodctl stop pod $ID >> /workspace/mx/safety.log 2>&1 || runpodctl pod stop $ID >> /workspace/mx/safety.log 2>&1
