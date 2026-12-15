#!/usr/bin/env bash
# Starts the app on port 5000 (used by the dev container).
cd "$(dirname "$0")"
nohup python app.py > app.log 2>&1 < /dev/null &
