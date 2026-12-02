#!/usr/bin/env bash
# Safety net for an AuditBench-8B pod: 45 minutes after the chain ends (done or aborted), stop the pod. The organisms are
# uploaded to Hugging Face by the chain itself, so nothing on the pod needs collecting except small logs.
S=/workspace/ab8/status
until grep -q "AB8_DONE\|CHAIN ABORT" $S 2>/dev/null; do sleep 60; done
echo "safety net armed: stop in 45 min unless collected $(date -u +%H:%M:%SZ)" >> $S
rm -f /workspace/hf_token
sleep 2700
[ -f /workspace/ab8/COLLECTED ] && exit 0
export RUNPOD_API_KEY=$(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_API_KEY=' | cut -d= -f2-)
ID=$(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_POD_ID=' | cut -d= -f2-)
echo "safety net: stopping pod $ID $(date -u +%H:%M:%SZ)" >> $S
runpodctl stop pod $ID >> /workspace/ab8/safety.log 2>&1 || runpodctl pod stop $ID >> /workspace/ab8/safety.log 2>&1
