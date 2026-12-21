#!/bin/zsh
# Double-click in Finder. Keep this window open while using the workbench.
cd -- "${0:A:h}" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
exec uv run optomech gui
