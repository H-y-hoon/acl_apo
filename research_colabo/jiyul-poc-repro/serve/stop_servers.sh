#!/usr/bin/env bash
# start_servers.sh로 띄운 vLLM 서버를 내린다. PORT(기본 8002)로 어느 서버인지 고른다.
cd "$(dirname "$0")"
f=logs/llama-3.1-8b-${PORT:-8002}.pid
[ -f "$f" ] && kill "$(cat "$f")" 2>/dev/null && echo "stopped $(cat "$f")"
rm -f "$f"
