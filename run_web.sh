#!/usr/bin/env bash
# run_web.sh — Launch script for Linux and macOS
set -e

cd "$(dirname "$0")"

# Activate virtualenv if present
if [ -d ".venv" ]; then
    source .venv/bin/activate
elif [ -d "venv" ]; then
    source venv/bin/activate
fi

python3 run.py
