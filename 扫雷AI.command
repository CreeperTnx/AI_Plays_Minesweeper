#!/bin/zsh
# macOS 双击启动：3 层卷积 AI 玩扫雷
cd "$(dirname "$0")"

if [[ -x ".venv/bin/python" ]]; then
  exec ".venv/bin/python" watch.py
else
  exec python3 watch.py
fi
