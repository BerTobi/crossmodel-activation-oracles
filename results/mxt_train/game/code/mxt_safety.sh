#!/usr/bin/env bash
# Safety net for a training pod: 90 minutes after the chain ends (done or aborted), stop the pod unless the results were
# collected. Stopping keeps /workspace and ends GPU billing.
S=/workspace/mxt/status
until grep -q "MXT_DONE\|CHAIN ABORT" $S 2>/dev/null; do sleep 60; done
echo "safety net armed: stop in 90 min unless collected $(date -u +%H:%M:%SZ)" >> $S
sleep 5400
[ -f /workspace/mxt/COLLECTED ] && exit 0
export RUNPOD_API_KEY=$(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_API_KEY=' | cut -d= -f2-)
ID=$(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_POD_ID=' | cut -d= -f2-)
echo "safety net: stopping pod $ID $(date -u +%H:%M:%SZ)" >> $S
runpodctl stop pod $ID >> /workspace/mxt/safety.log 2>&1 || runpodctl pod stop $ID >> /workspace/mxt/safety.log 2>&1
