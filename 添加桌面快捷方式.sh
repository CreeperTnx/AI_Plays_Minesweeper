#!/bin/bash
# 在桌面生成扫雷 AI 快捷方式；支持 macOS 和 Linux
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$OSTYPE" == darwin* ]]; then
  SHORTCUT="$HOME/Desktop/扫雷AI.command"
  cat > "$SHORTCUT" <<EOF
#!/bin/zsh
cd "$PROJECT_DIR"
if [[ -x ".venv/bin/python" ]]; then
  exec ".venv/bin/python" watch.py
else
  exec python3 watch.py
fi
EOF
  chmod +x "$SHORTCUT"
  echo "已创建桌面快捷方式：$SHORTCUT"
elif [[ "$OSTYPE" == linux* ]]; then
  mkdir -p "$HOME/Desktop"
  SHORTCUT="$HOME/Desktop/扫雷AI.desktop"
  cat > "$SHORTCUT" <<EOF
[Desktop Entry]
Type=Application
Name=扫雷 AI
Comment=3 层卷积 AI 玩扫雷
Exec=bash -lc 'cd "$PROJECT_DIR" && if [ -x .venv/bin/python ]; then exec .venv/bin/python watch.py; else exec python3 watch.py; fi'
Terminal=true
Categories=Game;
EOF
  chmod +x "$SHORTCUT"
  echo "已创建桌面快捷方式：$SHORTCUT"
else
  echo "暂不支持当前系统：$OSTYPE"
  exit 1
fi
