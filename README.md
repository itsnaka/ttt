# Tank Turn Tactics — simulator

An engine for an adapted version of Halfbrick's *Tank Turn Tactics* prototype, built so agents can play it.
Pure Python 3.9, no dependencies.

## Rules as implemented (defaults in `ttt/config.py`)

| Rule | Default |
|---|---|
| Board | 15×15 |
| Players | 10, each on a random unique square |
| Hearts | 3 at start; 0 hearts = destroyed |
| Range | 2 at start, **max 4**, Chebyshev distance (a square around the tank) |
| Time | A **tick** is one unit of game time. **At most one player action happens per tick.** |
| Day | 100 ticks. At the start of each day ("dawn") every living tank gets +1 AP; unspent AP carries over. Tanks start with 1 AP. |
| Move | 1 AP, to one of the 8 neighbouring squares if it is empty and on the board |
| Shoot | 1 AP, a living tank in range loses 1 heart |
| Upgrade range | 3 AP, +1 range (up to 4) |
| Add heart | 3 AP, +1 heart |
| Give AP | Give any amount of your AP to a living tank in range (costs exactly what you give) |
| Death | The destroyed tank is removed from play. Its unspent AP is lost. |
| Information | **Public:** every living tank's position (so all movement), who killed whom, draw offers, and public announcements. **Private:** everyone's hearts, AP and range, and every other action. Victims know they were hit, but not by whom. Recipients know who sent them AP. |
| Offer / withdraw draw | 0 AP, public, and uses the tick's action. 2 per day (`draw_actions_per_day`). If every living tank is offering at once, the game ends in a draw. A death cancels all standing offers. |
| Team actions | Invite, accept, leave, set main team, announce, denounce. 0 AP, any distance, and they **don't use ticks**: they take effect immediately, whenever the player wants, up to 5 per day (`team_actions_per_day`). See [Teams, announcements and the jury](#teams-announcements-and-the-jury). |
| Jury | At the start of each day, each destroyed player casts **one** vote for a living tank. A tank with 3+ votes gets +1 AP. |
| Friendliness | Every tank keeps a private 0–10 score for every other tank (0 = most enemy-like, 10 = most friendly), set by its own policy. One fixed rule: if A kills B, B's score for A is 0. |
| End | Last tank standing, an agreed draw, or a timeout at `max_ticks` |

**Priority:** On every tick, every living player who can act is asked, in random order.
- **Tick actions** (move, shoot, give AP, upgrade, heart, draw offers) are requests. If more than one player
  submits a legal one, the engine picks one at random and drops the others (it logs this as a `contention`
  event). The losers see the new state and can try again on the next tick.
- **Team actions** happen immediately, outside this one-per-tick limit. After each one, the player is asked
  again, so it can do several and then still request a tick action.

Illegal actions are rejected and logged without using up the tick.

Every rule that differs between sources is a field in `GameConfig`: killer takes AP, diagonal moves,
distance metric, caps, `reveal_shooter_to_victim`, and `reveal_gift_sender`.

Every logged event has a `visible_to` field: `"all"`, a list of player ids, or `[]` for nobody (god view only).
Events marked `view_only` are a player's own version of something the god view already shows, such as `hit`, `received_ap` or `dropped`.
The engine uses the same tags to build each agent's observation, so the viewer shows exactly what each agent knew.

## Teams, announcements and the jury

**Teams.** Any player can invite any other player, at any distance, into one of its teams or into a new
team. The invitee can accept. A player can be in any number of teams: a main team plus side pacts or
convenience alliances, some of them perhaps a ploy. Team actions cost nothing, don't use ticks, and can be
taken at any moment the player is asked, up to 5 per day.

- **Priority.** Each player ranks its own teams. Rank 1 is its **main team**. The first team you join
  starts as main, and later teams join below it. `set_main` promotes another team, for example when it has
  better long-term prospects. Your teammates don't see how you rank the team.
- **Not binding.** Nothing stops you shooting a teammate. Backstabbing is just shooting someone you share a
  team with. It is logged as a god-view-only `betrayal` event. Victims learn they were hit, not by whom.
  Kills are public, so a teammate killing a teammate is visible to everyone.
- **What each player knows.** You know the full roster of every team you're in, and the invites sent to
  you. You don't know who else is teamed with whom: you have to infer coalitions from behaviour
  (movement, kills, AP gifts) and from announcements.

**Announcements.** `announce` publicly claims "I am allied with X, Y". `denounce` publicly retracts
such a claim. Claims are never checked against real teams, so a player can announce a team truthfully,
keep a real team secret, or claim an alliance it doesn't have. Every player sees every claim, and has to
judge which ones to trust.

**Friendliness.** Every tank keeps its own book: a score from 0 (most enemy-like) to 10 (most friendly)
for each of the other 9 tanks. All scores start at 5. How a tank moves its scores is up to that tank:
team deals, AP gifts, announcements it believes or doubts, hits it suspects came from someone, betrayals
it has seen. The engine never prescribes it. The single fixed rule: **if A kills B, B's score for A becomes
0, permanently.** Books are private; the god view shows all of them.

- Scripted bots each use their own reading of events (see [Built-in bots](#built-in-bots)).
- The RL agent learns its book: a network output trained to predict how each tank will actually treat it.

**Jury.** Destroyed tanks stay on their teams' rosters and sit on the jury. At the start of each day, every
juror (in random order, seeing the votes already cast) casts **one vote** for one living tank. Any tank with
at least `jury_threshold` (3) votes gets `jury_award` (1) extra AP. Only jurors see the votes, and the tank
that gets AP learns it did. Votes don't use the tick's action.

That single vote is meant to both raise the juror's friends and hurt its enemies. The default rule
(`Policy.vote`, used by every bot and the RL agent) reads the juror's friendliness book:

- **Value:** extra AP helps the tank that gets it and threatens the tanks around it. So each candidate is
  worth how friendly it is, plus half of how hostile the tanks within reach of it are (both on a −1..+1
  scale).
- **Best target:** a friend parked next to the juror's enemies, such as its killer, whom it rates 0.
- **Coordination:** a vote only matters if the tank reaches 3, so the rule leans toward a candidate one
  vote short, and away from one that already has enough.
- **Abstaining:** if no candidate is worth anything, the juror doesn't vote.

So a team keeps paying off after you die, and killing has a price: your victim never votes for you, and
votes for whoever can hurt you.

## Incentives: what every player maximises

Every player is scored the same way (`ttt/scoring.py`):

| Outcome | Points |
|---|---|
| Win (last tank standing) | 1 to the winner, 0 to everyone else |
| Draw among the n survivors (only with 5 or fewer left) | 0.5/n to each survivor (they split half a point), 0 to the dead |
| Timeout (`max_ticks`, default 200k ticks, 20k in training) | 0 to everyone |

**Collaboration incentive:** the draw. A draw needs *every* living tank to offer it, any death cancels
the offers, and it can only be offered once 5 or fewer tanks are left (`draw_max_alive`). The survivors
split half a point (`draw_points` = 0.5), so a 3-way draw pays 1/6 each.

A draw is worth less than an even chance at the win (0.5/n against 1/n), so it pays for a survivor who
expects to lose the fight: someone outgunned, or caught between enemies. That's when keeping a likely ally
alive can be worth more than killing them, and when giving AP (to an ally, to buy a draw) becomes useful.
Stopping early doesn't pay: with more than 5 tanks left there's no draw at all.

Teams and the jury give cooperation short-term value: pooled AP, players you don't have to watch, and
AP from the jury after teammates die. The scoring keeps backstabbing attractive: 1 point for a win beats
1/6 of a point for a three-way draw.

The trained agent (`rl`) maximises expected points directly: in evaluation that number is its reward.
Training adds a fading teammate bonus early on (see below).

Scripted bots have **two independent attributes**, written `style/loyalty`, for example `sniper/0.7`:

| Play style (how it fights) | |
|---|---|
| `aggressive` | Shoots the non-friend in range it has damaged most; otherwise moves toward the nearest one. |
| `sniper` | Stays put and saves for range until a non-friend is in reach, then shoots. At max range it moves in. |
| `random` | Takes a random legal tick action 5% of the time. Never shoots friends. |
| `idle` | No tick actions. Its team trait still does diplomacy. |

| Loyalty (how it treats its teams), a sliding scale from 0 to 1 | at 1.0 | at 0.0 |
|---|---|---|
| Recruiting | invites tanks within 4 squares into its main team, up to 4 members | within 6, up to 6 |
| Joining | tanks it likes (score ≥ 6) or nearby ones, at most 2 teams | anyone, up to 6 teams |
| Announcing | its main team, honestly | pads it with a false alliance 60% of the time |
| Teammates it won't shoot | those it scores ≥ 2 | only those it scores ≥ 7 |
| Endgame | never stabs; offers a draw once only teammates are left, and after 5 days stops protecting those who refuse | stabs everyone once 6 or fewer tanks are left, or when only teammates remain; never offers a draw |
| Sharing AP | gives spare AP to a teammate in range 40% of the time | never |
| A teammate kills a teammate | leaves that team and publicly disowns the killer | ignores it |

Values in between interpolate. `loyal` and `traitor` are shorthand for 0.9 and 0.1. `solo` (or a bare
style name like `sniper`) means no diplomacy at all.

Every scripted bot also keeps a friendliness book, using its own reading of events:
- **Raises a score:** joining a team with someone (more for the main team), being invited, receiving AP,
  being publicly named an ally.
- **Lowers a score:** someone leaving its team, disowning it publicly, killing one of its teammates, or
  killing a tank they had publicly called an ally.
- **Suspicion:** when it's hit without knowing by whom, it lowers its score a little for every tank that
  could have reached it.

In 60 games of the default lineup (4 aggressive, 3 sniper, 3 random, with loyalties spread from 0 to 1):
- outcomes: 32 wins, 28 draws, no timeouts;
- average points per seat by play style: sniper 0.194, random 0.037, aggressive 0.018;
- by loyalty: mid (0.4–0.6) 0.106, low (0–0.3) 0.100, high (0.7–1) 0.039.

## Usage

```bash
python3 -m ttt.run --seed 1                                   # one game -> logs/game_seed1.jsonl
python3 -m ttt.run --games 200 --logdir ''                    # batch, win counts by policy
python3 -m ttt.run --policies sniper/0.9,sniper/0.1,aggressive/0.5,aggressive/0.2,random/0.7

python3 -m ttt.replay logs/game_seed1.jsonl                   # interactive step-through
python3 -m ttt.replay logs/game_seed1.jsonl --events          # full event list
python3 -m ttt.replay logs/game_seed1.jsonl --tick 500        # board at tick 500

python3 -m ttt.viz logs/game_seed1.jsonl                      # visual replay in the browser
python3 -m ttt.viz --blank -o viewer.html                     # empty viewer: drag any log onto it

python3 -m unittest -v                                        # tests
```

Replay keys: `n`/Enter next event tick, `p` previous event tick, `+`/`-` one tick, `g 1234` go to a tick, `q` quit.

## Visual replay

`python3 -m ttt.viz <log>` writes a self-contained `.html` next to the log and opens it.

- **View as:** *God view* shows the true state of everything. Pick **P0–P9** to see only what that player could see.
  Other tanks become positions plus `?`, and the event feed and timeline shrink to what that player saw.
  A side panel lists what the player has learned: hits they landed, hits they took (shooter unknown), AP gifts,
  how often they were beaten to the punch, and the public kill feed.
- **Board:** each tank shows its AP (`?` where the current view can't know it) under a gamer tag like `P2·sniper`. Also shown: the selected tank's range (in a player view, always your own), movement trails, and wreck markers.
  The current tick's events are animated: shot lines, hit flashes, gift lines, range and heart pulses, and "too slow" badges.
  Badges also mark invites, joins, announcements, betrayals 🗡 and jury awards ⚖.
- **Team links:**
  - God view: a line between every two living tanks that share a team. The line is solid if both rank that team as
    their main team, dashed if one does, and dotted if neither does.
  - Player view: only that player's own teams.
  - Public claims, which may be lies, can be shown as dotted orange arcs.
- **Friendliness panel:**
  - God view: every tank's book as a 10×10 grid. Rows show whose book it is; cells are red for 0, grey for 5
    and green for 10. ✖ marks a killer pinned at 0.
  - Player view: that player's own scores as bars. On the board, a coloured ring around each other tank shows
    how the player rates it.
- **Teams & jury panel:**
  - God view: true rosters (★ marks a player's main team), pending invites, public claims, and the last jury round.
  - Player view: what that player knows: its teams in priority order, its invites, the public claims, and the jury
    round. A player sees the votes only once it is a juror.
- **Timeline:** every event as a marker coloured by type, with faint lines at each AP grant. Click or drag to scrub.
- **Keys:** space play/pause · ←/→ previous/next event · shift+←/→ one tick · `g` god view · `0`–`9` player view.
- **URL options:** `?lens=2&tick=500`.

## Log format (JSONL)

- `header`: seed, config, policy names, initial state
- `tick`: one line for each tick where something happened: `events` and the full `state` after the tick.
  Ticks that are not logged have the same state as the last logged tick.
- `end`: winner, placements (1st → last), reason, stats

Event types: `ap_grant`, `move`, `shoot`, `hit`, `death`, `loot`, `give_ap`, `received_ap`, `upgrade_range`,
`add_heart`, `contention`, `dropped`, `rejected`, `offer_draw`, `withdraw_draw`, `draw_offers_reset`, `draw`,
`invite`, `join`, `leave`, `set_main`, `announce`, `denounce`, `betrayal`, `jury_vote`, `jury_round`, `jury_award`.
States also carry the teams, priorities, claims, pending invites, jury votes and every tank's friendliness book.

## Plugging in an agent

```python
from ttt import Policy, legal_actions, Action

class MyAgent(Policy):
    name = "mine"
    def act(self, obs):            # called while you're alive, awake, and have AP or team/draw actions left
        legal = legal_actions(obs, self.cfg)
        return legal[0] if legal else None   # or None to wait, or WAIT to sleep until something happens
        # a team action takes effect at once, and you're asked again

    def vote(self, obs):           # optional: called each day while you're on the jury
        return super().vote(obs)   # default: one vote that helps friends and hurts enemies (by your book)
```

Set `self.friendliness[j]` (0–10) however you like; the runner records it after each call.

`obs` is a JSON-friendly dict:
- `tick` and `next_ap_tick`
- `self`: your full state
- `tanks`: `{id, x, y, draw_offer}` for each living tank
- `kills`: the public kill feed
- `teams`: your teams in priority order, `{id, members, rank}` (rank 1 = main)
- `invites` (to you) and `sent` (by you): pending invites
- `claims`: every player's public alliance claims
- `friendliness`: your own book, as recorded (your killer pinned at 0)
- `jury`: the jurors, the threshold, and (only if you're a juror) today's votes
- `new_events`: the events you saw since you were last asked

Agents have to keep their own memory, because other players' hearts are never shown.
To use it from the command line, add it to `make_policy` in `ttt/policies.py`.

## Reinforcement learning (PPO self-play)

```bash
python3 -m ttt.rl.train --run first --iters 300            # train (CPU workers + GPU/MPS updates)
python3 -m ttt.rl.train --run first --iters 300 --resume   # continue
python3 -m ttt.rl.train --run r3 --iters 200 --init runs/r2/iter_0250.pt   # new run from another run's checkpoint
python3 -m ttt.rl.evaluate runs/r2/iter_0250.pt runs/r3/best.pt sniper/0.5 --games 200   # compare on the same games
python3 -m ttt.run --policies rl:runs/first/best.pt,sniper,sniper,aggressive,aggressive,random --games 100
python3 -m ttt.viz runs/first/sample_iter0100.jsonl        # watch an evaluation game
```

- **Decisions:** the agent is asked when it is awake and has AP or team/draw actions left. Its choices:
  - wait (sleep until it *sees* something happen);
  - move (8 directions), upgrade range, add heart;
  - offer or withdraw a draw;
  - aimed at the tank on a cell:
    - shoot it, or give it 1 AP;
    - invite it into my main team, or into a new side pact;
    - accept its invite;
    - leave a team I share with it, or make that shared team my main;
    - publicly claim an alliance with it, or retract that claim.

  Illegal choices are masked out (2,038 choices in total). Team actions it picks take effect at once and
  it decides again.
- **Inputs:** 20 board planes and 26 numbers, built only from what that player could see:
  - About each other tank: whether it's in my main team or a side team, invites either way, whether it claims
    an alliance with me and I with it, how many claims it makes, whether it killed a member of one of my
    teams, its kills, and whether it killed a tank it had publicly claimed as an ally (a known liar).
  - The original features: hits landed, AP traded, draw offers, how recently it moved.
  - The 26 numbers add team counts, dead teammates (my jurors), pending invites, team and draw actions left
    today, whether my range is maxed, the jury size, and the AP the jury gave me.
- **Network:** a residual CNN feeds a GRU recurrent core (about 195k parameters). The GRU carries memory
  from decision to decision, so the agent can learn patterns over time: who kept their word, who went quiet,
  who turned. Nine board-shaped heads score each action aimed at each cell.
- **Friendliness:** a tenth board-shaped head gives the agent's 0–10 score for the tank on each cell. That is
  its friendliness book: it's refreshed at every decision, and its jury vote reads it. It is trained to predict
  how that tank will actually treat the agent from then on: `5 + 5·tanh((AP it will give me − hits it will
  land on me) / 2)`, or 0 if it will kill me. That's a loss on top of PPO (`--friend-coef 0.5`). So the agent
  forms its own suspicions from what it has seen; nobody hands it rules.
- **Training:**
  - Each iteration plays a batch of games ("tables") in parallel:
    - **self-play**, 15% (`--selfplay-frac`): all 10 seats are the agent;
    - **loyal**, 35% (`--loyal-frac`): 1–2 copies of the agent among scripted bots with loyalty 0.8–1.0;
    - **mixed**, the rest: 1–3 copies among scripted bots and the **league** of frozen earlier versions of itself.
  - The league holds 12 versions (`--pool-size`): the newest 6, and 6 older ones kept spread over the whole history.
    `--init` and `--resume` refill it from the saved checkpoints.
  - Scripted opponents draw a play style and, except at loyal tables, a loyalty from 0 to 1, so the agent meets
    partners it can trust, partners that will betray it, and everything in between.
  - Every seat the agent plays adds training data, so one self-play game gives 10 seats of data and the
    others 1–3. `metrics.csv` records each kind's share of the trained decisions (`share_selfplay`, …).
    Run r2 used 40% self-play games, which was about 77% of its data. It got worse against loyal bots
    late in training, which led to the loyal tables.
  - PPO trains on chunks of 16 consecutive decisions, each starting from the recorded GRU state.
  - **Reward:** the end-of-game points. During training only, there is also a teammate bonus
    (`--team-bonus 0.3`): 0.3 × the average points of the other members of the agent's main team. It fades
    linearly to 0 by iteration 150 (`--team-bonus-iters`). It helps the agent discover cooperation; after
    it fades, the reward is the agent's own points only. Set `--team-bonus 0` to turn it off.
  - `metrics.csv` and the progress line track cooperation in self-play games: joins, announcements,
    AP given to teammates, betrayal shots and kills, and jury awards.
- **Evaluation:** every 10 iterations, 60 games with the agent in one seat. The other 9 seats are
  3 snipers, 4 aggressive and 2 random, with loyalty:
  - `vs_mix`: 0, 0.125, …, 1 across the seats;
  - `vs_loyal`: all 0.9;
  - `vs_traitor`: all 0.1.

  Results are compared with a `sniper/0.5` bot playing the same seat.
- **Choosing `best.pt`:** 60 games per lineup is too noisy to pick a winner. When a quick evaluation's average over the
  three lineups is among the 3 best so far (`--confirm-top`), a large check runs: 200 games per lineup
  (`--confirm-games`), on the same games and seats as `ttt.rl.evaluate`. `best.pt` is the checkpoint with the best
  large-check average. With `--init`, the starting checkpoint is checked first and is the score to beat.
- **Outputs:** `runs/<run>/`: `latest.pt`, `best.pt`, `iter_XXXX.pt`, `metrics.csv`, and `sample_iterXXXX.jsonl`
  game logs for the viewer.

### On the DGX Spark

The script uses the `spark` SSH alias, including the username and key in SSH configuration.
Set `SPARK_HOST` and `SPARK_USER` if you use a different target.

```bash
scripts/spark.sh setup                      # copy code, build venv with CUDA torch, run tests
scripts/spark.sh train first --iters 300    # runs in the background on the Spark
scripts/spark.sh status                     # tail progress + GPU use
scripts/spark.sh pull                       # copy runs/ back to this machine
scripts/spark.sh progress first             # pull, then open the progress dashboard
scripts/spark.sh watch first 5              # pull and rebuild the dashboard every 5 minutes
```

### On a Mac with little memory

```bash
scripts/mac_train.sh first 400              # 28 games/iter, 4 workers; resumes from latest.pt
```

It checks memory every 10 s. Below 12% free (or at critical memory pressure), it stops training, waits
for memory to recover, and resumes from the last saved iteration with half as many games per iteration.

### Watching progress

```bash
python3 -m ttt.progress runs/first --open   # writes runs/first/progress.html
```

A single page built from `metrics.csv` and the sample games:
- **Against the scripted bots:** points per game in each evaluation lineup, next to the `sniper/0.5` bot
  in the same seat and a 1-in-10 share of a point (0.10), plus outright wins.
- **How it plays against itself:** in all-agent games, team joins, announcements, AP given to teammates,
  shots at and kills of teammates, jury awards, the share of games ending in a draw, and game length.
  This is where cooperation and betrayal show up.
- **Training health:** entropy, KL, value and friendliness losses, clipped fraction, data per iteration.
- **Sample games:** one per evaluation. Each opens in the replay viewer from the agent's seat.

Hovering any chart marks the same iteration on every chart. A table view lists every number.

**Game catalog** (`runs/<run>/games.html`, linked from the dashboard): every logged game in one list, newest
iteration first, with the replay beside it.
- Filter by kind (self-play, each bot lineup, eval samples) or by result (agent won, survived, destroyed,
  draws, games where a teammate killed a teammate).
- Step through games with `[` and `]`, or the prev/next buttons.
- Each game links by its address (`games.html#iter_0150_selfplay`).

Besides the one eval sample per evaluation, `python3 -m ttt.rl.gallery runs/<run>` plays four more games
with every saved checkpoint (`iter_XXXX.pt`, every 10 iterations): one where all 10 seats are the agent,
and one against each evaluation lineup. It skips games already logged. `scripts/spark.sh progress` and
`watch` run it on the Spark for you.

## Built-in bots

Any play style combined with any loyalty, as `style/loyalty`. See the tables in
[Incentives](#incentives-what-every-player-maximises).
- Styles: `aggressive`, `sniper`, `random`, `idle`.
- Loyalty: a number from 0 to 1, or `loyal` (0.9), `traitor` (0.1), `solo` (no diplomacy).
