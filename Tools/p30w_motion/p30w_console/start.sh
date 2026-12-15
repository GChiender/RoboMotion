#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(realpath "$0")
cd "$(dirname "$here")/../../.."
if [[ $# -eq 0 ]];then
  url='http://127.0.0.1:18730/'
  console_ready() {
    curl --noproxy '*' -fsS --max-time 1 "${url}ready" 2>/dev/null | grep -q '"p30w_console"'
  }
  if ! console_ready; then
    if ! systemctl --user is-active --quiet p30w-sim-console.service; then
      systemd-run --user --collect --unit=p30w-sim-console "$here" --port 18730
    fi
    for attempt in {1..120}; do
      if console_ready; then break; fi
      sleep .15
    done
  fi
  if ! console_ready;then
    echo '仿真控制台启动失败。请检查 journalctl --user -u p30w-sim-console.service' >&2
    exit 1
  fi
  chrome="$HOME/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome"
  if systemctl --user is-active --quiet p30w-sim-window.service; then
    # Reuse the one controller window, including after it has been minimized.
    exec /usr/bin/python3 - <<'WINDOW'
import gi
gi.require_version('Wnck', '3.0')
gi.require_version('Gtk', '3.0')
from gi.repository import Wnck, Gtk, GdkX11
screen = Wnck.Screen.get_default()
screen.force_update()
for window in screen.get_windows():
    if window.get_name() == 'P30W · 仿真控制台':
        clock = Gtk.Invisible.new()
        stamp = GdkX11.x11_get_server_time(clock.get_window())
        window.activate(stamp)
        break
WINDOW
  fi
  if [[ -x "$chrome" ]];then
    exec systemd-run --user --collect --unit=p30w-sim-window "$chrome" --app="$url" \
      --no-first-run --disable-background-networking --disable-sync --no-default-browser-check \
      --user-data-dir="$HOME/.cache/robodog-p30w-window" --window-size=1366,850
  fi
  exec xdg-open "$url"
fi
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
exec "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bu -m p30w_console.server "$@"
