"""Step through a game log tick by tick.

    python3 -m ttt.replay logs/game_seed1.jsonl            # interactive
    python3 -m ttt.replay logs/game_seed1.jsonl --tick 450 # print one tick
    python3 -m ttt.replay logs/game_seed1.jsonl --events   # print every event

Interactive keys (then Enter):
    n / Enter   next event tick        p   previous event tick
    +           next tick (+1)         -   previous tick (-1)
    g 1234      go to tick 1234        q   quit
"""
from __future__ import annotations

import argparse
import bisect
import json
from typing import List, Optional


class Replay:
    def __init__(self, path: str):
        self.header: dict = {}
        self.end: Optional[dict] = None
        self.ticks: List[int] = []
        self.frames: List[dict] = []  # {"tick", "events", "state"} in tick order
        with open(path) as f:
            for line in f:
                rec = json.loads(line)
                if rec["type"] == "header":
                    self.header = rec
                elif rec["type"] == "tick":
                    self.ticks.append(rec["tick"])
                    self.frames.append(rec)
                elif rec["type"] == "end":
                    self.end = rec
        self.board_size = self.header["config"]["board_size"]
        self.last_tick = self.end["tick"] if self.end else (self.ticks[-1] if self.ticks else 0)

    def state_at(self, tick: int) -> dict:
        """State at the end of `tick` (unlogged ticks repeat the previous state)."""
        i = bisect.bisect_right(self.ticks, tick) - 1
        return self.header["state"] if i < 0 else self.frames[i]["state"]

    def events_at(self, tick: int) -> List[dict]:
        i = bisect.bisect_left(self.ticks, tick)
        return self.frames[i]["events"] if i < len(self.ticks) and self.ticks[i] == tick else []

    def next_event_tick(self, tick: int) -> int:
        i = bisect.bisect_right(self.ticks, tick)
        return self.ticks[i] if i < len(self.ticks) else self.last_tick

    def prev_event_tick(self, tick: int) -> int:
        i = bisect.bisect_left(self.ticks, tick) - 1
        return self.ticks[i] if i >= 0 else 0

    # -- rendering ------------------------------------------------------------
    def render(self, tick: int) -> str:
        state = self.state_at(tick)
        n = self.board_size
        grid = [["." for _ in range(n)] for _ in range(n)]
        for t in state["tanks"]:
            if t["alive"]:
                grid[t["y"]][t["x"]] = str(t["id"])
        names = self.header.get("policies", [])
        day = self.header["config"].get("ap_interval", 100)
        out = ["Tick %d / %d  (day %d)   seed=%s" % (tick, self.last_tick, tick // day, self.header.get("seed"))]
        out.append("    " + " ".join("%x" % c if c < 16 else "+" for c in range(n)))
        for y in range(n):
            out.append("%3d " % y + " ".join(grid[y]))
        out.append("")
        out.append(" id  policy       pos      hearts  ap  range")
        for t in state["tanks"]:
            name = names[t["id"]] if t["id"] < len(names) else "?"
            status = "" if t["alive"] else "  DEAD"
            out.append(" %2d  %-11s (%2d,%2d)   %5d  %3d  %5d%s"
                       % (t["id"], name, t["x"], t["y"], t["hearts"], t["ap"], t["range"], status))
        teams = state.get("teams", {})
        if teams:
            out.append("")
            out.append(" teams (true rosters; ★ = that member's main team)")
            prio = state.get("priority", [])
            for tid, members in sorted(teams.items(), key=lambda kv: int(kv[0])):
                tags = ["P%d%s" % (m, "★" if prio and prio[m] and prio[m][0] == int(tid) else "") for m in members]
                out.append("   T%s: %s" % (tid, " ".join(tags)))
        fr = state.get("friendliness")
        if fr:
            out.append("")
            out.append(" friendliness (row = whose book, 0 enemy .. 10 friend)")
            out.append("      " + " ".join("%3d" % j for j in range(len(fr))))
            for a, row in enumerate(fr):
                out.append("   P%d " % a + " ".join("  ." if v is None else "%3.0f" % v for v in row))
        claims = state.get("claims", [])
        if any(claims):
            out.append(" public claims: " + "; ".join("P%d says allied with %s" % (i, c) for i, c in enumerate(claims) if c))
        evs = [e for e in self.events_at(tick) if not e.get("view_only")]
        out.append("")
        out.append("Events this tick:" if evs else "(no events this tick)")
        out.extend("  " + describe(e) for e in evs)
        if self.end and tick >= self.end["tick"]:
            out.append("")
            out.append("GAME OVER (%s): winner=%s points=%s"
                       % (self.end["reason"], self.end["winner"], self.end.get("points")))
        return "\n".join(out)


def describe(e: dict) -> str:
    t = e["type"]
    p = e.get("player")
    if t == "ap_grant":
        return "+%d AP to players %s" % (e["amount"], e["players"])
    if t == "move":
        return "P%d moves %s -> %s" % (p, tuple(e["from"]), tuple(e["to"]))
    if t == "shoot":
        return "P%d shoots P%d" % (p, e["target"])
    if t == "hit":
        return "P%d is hit%s, %d hearts left" % (p, (" by P%d" % e["by"]) if "by" in e else "", e["hearts"])
    if t == "death":
        return "P%d is destroyed by P%d (public)" % (p, e["killer"])
    if t == "loot":
        return "P%d loots %d AP from P%d" % (p, e["amount"], e["from"])
    if t == "received_ap":
        return "P%d receives %d AP%s" % (p, e["amount"], (" from P%d" % e["from"]) if "from" in e else "")
    if t == "dropped":
        return "P%d's %s did not happen (someone else acted first)" % (p, e["action"]["type"])
    if t == "give_ap":
        return "P%d gives %d AP to P%d" % (p, e["amount"], e["target"])
    if t == "upgrade_range":
        return "P%d upgrades range to %d" % (p, e["range"])
    if t == "add_heart":
        return "P%d adds a heart (now %d)" % (p, e["hearts"])
    if t == "contention":
        lost = ", ".join("P%d %s" % (d["player"], d["action"]["type"]) for d in e["dropped"])
        return "contention: P%d acted first; dropped: %s" % (e["winner"], lost)
    if t == "offer_draw":
        return "P%d offers a draw (%d/%d agree)" % (p, e["offers"], e["alive"])
    if t == "withdraw_draw":
        return "P%d withdraws their draw offer" % p
    if t == "draw_offers_reset":
        return "a tank died, so all draw offers lapse"
    if t == "draw":
        return "DRAW agreed by %s" % e["players"]
    if t == "invite":
        what = "a new team" if e["team"] is None else "T%d %s" % (e["team"], e["members"])
        return "P%d privately invites P%d into %s" % (p, e["target"], what)
    if t == "join":
        return "P%d joins %sT%d (invited by P%d); members now %s" % (p, "new team " if e["new"] else "", e["team"], e["via"], e["members"])
    if t == "leave":
        return "P%d leaves T%d; members now %s" % (p, e["team"], e["members"])
    if t == "set_main":
        return "P%d makes T%d its main team (priority %s)" % (p, e["team"], e["priority"])
    if t == "announce":
        return "P%d publicly claims alliance with %s" % (p, e["allies"])
    if t == "denounce":
        return "P%d publicly retracts its alliance with P%d" % (p, e["target"])
    if t == "betrayal":
        return "BETRAYAL: P%d %s teammate P%d (shared teams %s)" % (p, "kills" if e["kill"] else "shoots", e["target"], e["teams"])
    if t == "jury_vote":
        return "juror P%d votes for P%d" % (p, e["target"])
    if t == "jury_round":
        return "jury tally: %s" % ", ".join("P%s: %d" % kv for kv in e["tally"].items())
    if t == "jury_award":
        return "the jury gives P%d +%d AP (%d votes)" % (p, e["amount"], e["votes"])
    if t == "rejected":
        return "P%d rejected %s: %s" % (p, e["action"], e["reason"])
    return json.dumps(e)


def interactive(r: Replay) -> None:
    tick = 0
    while True:
        print("\033[2J\033[H" + r.render(tick))
        print("\n[n]ext event  [p]rev event  [+/-] one tick  [g N] goto  [q]uit")
        try:
            cmd = input("> ").strip()
        except EOFError:
            return
        if cmd in ("", "n"):
            tick = r.next_event_tick(tick)
        elif cmd == "p":
            tick = r.prev_event_tick(tick)
        elif cmd == "+":
            tick = min(tick + 1, r.last_tick)
        elif cmd == "-":
            tick = max(tick - 1, 0)
        elif cmd.startswith("g"):
            try:
                tick = max(0, min(int(cmd[1:].strip()), r.last_tick))
            except ValueError:
                pass
        elif cmd == "q":
            return


def main() -> None:
    ap = argparse.ArgumentParser(description="Step through a Tank Turn Tactics game log.")
    ap.add_argument("log")
    ap.add_argument("--tick", type=int, help="print the board at this tick and exit")
    ap.add_argument("--events", action="store_true", help="print every event and exit")
    args = ap.parse_args()
    r = Replay(args.log)
    if args.events:
        for fr in r.frames:
            for e in fr["events"]:
                if e.get("view_only"):
                    continue
                print("%7d  %s" % (fr["tick"], describe(e)))
        if r.end:
            print("GAME OVER at %d (%s): winner=%s points=%s"
                  % (r.end["tick"], r.end["reason"], r.end["winner"], r.end.get("points")))
    elif args.tick is not None:
        print(r.render(max(0, min(args.tick, r.last_tick))))
    else:
        interactive(r)


if __name__ == "__main__":
    main()
