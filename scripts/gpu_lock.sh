#!/usr/bin/env bash
# Run one GPU command at a time across all queues and agents (CLAUDE.md: one GPU job at a time).
# Usage: scripts/gpu_lock.sh <command> [args...]   (blocks until the GPU lock is free)
set -euo pipefail
LOCK="${XRB_GPU_LOCK:-/home/shravan/Workspace/XRayGpt/logs/gpu.lock}"
mkdir -p "$(dirname "$LOCK")"
exec flock "$LOCK" "$@"
