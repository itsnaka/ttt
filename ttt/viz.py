"""Build a self-contained HTML replay for a game log and open it.

    python3 -m ttt.viz logs/game_seed1.jsonl            # writes logs/game_seed1.html, opens it
    python3 -m ttt.viz logs/game_seed1.jsonl --no-open
    python3 -m ttt.viz --blank -o viewer.html            # empty viewer: drag any .jsonl onto it

URL options on the generated page: ?lens=2 (start as player 2), ?tick=500.
"""
from __future__ import annotations

import argparse
import json
import os
import webbrowser
from typing import Optional

TEMPLATE = os.path.join(os.path.dirname(__file__), "viewer.html")
PLACEHOLDER = "__GAME_DATA__"


def build_html(log_path: Optional[str]) -> str:
    with open(TEMPLATE) as f:
        html = f.read()
    if log_path is None:
        return html.replace(PLACEHOLDER, "", 1)
    with open(log_path) as f:
        lines = [l for l in f.read().splitlines() if l.strip()]
    data = json.dumps(lines).replace("</", "<\\/")  # safe inside <script>
    return html.replace(PLACEHOLDER, data, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Make an HTML replay of a Tank Turn Tactics log.")
    ap.add_argument("log", nargs="?", help="a .jsonl game log")
    ap.add_argument("-o", "--out", help="output .html (default: next to the log)")
    ap.add_argument("--blank", action="store_true", help="write an empty viewer you can drop logs onto")
    ap.add_argument("--no-open", action="store_true", help="don't open a browser")
    args = ap.parse_args()
    if not args.log and not args.blank:
        ap.error("give a log file, or --blank")
    out = args.out or (os.path.splitext(args.log)[0] + ".html" if args.log else "viewer.html")
    with open(out, "w") as f:
        f.write(build_html(None if args.blank else args.log))
    print("wrote", out)
    if not args.no_open:
        webbrowser.open("file://" + os.path.abspath(out))


if __name__ == "__main__":
    main()
