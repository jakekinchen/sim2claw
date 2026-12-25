#!/bin/zsh
set -eu
cd "$(dirname "$0")/../.."
exec /usr/bin/python3 tools/private_twin/bench_host.py
