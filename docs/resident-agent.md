# Resident agents (experimental)

The resident is a native, durable loop around an OpenAI-compatible model. It runs
as the agent Unix user and uses that account's Ubuntu environment through real
PTY terminals. It can run installed programs, write programs, keep commands
running, send terminal input, communicate with peers and ask the human for help.
It does not require Qwen Code or another agent CLI to perform its work.

The inference server and the resident loop are separate processes. Installing
the resident does not move a running inference server into the agent account or
start a GPU workload. Provision the runtime and model files separately before
starting an agent-owned server, using the normal GPU guard and an agreed window.
Graphical desktop attachment and a built-in vision/computer-use interface are
not implemented; available Ubuntu automation programs can be used through the
terminal under the account's normal permissions.

## Start and use a resident

New here: [the quickstart](ember-quickstart.md) goes from install to the first conversation, and [the guide](ember.md)
covers the security model, where things live and troubleshooting; read its [known limits](ember.md#known-limits)
first. This page is the reference. After `caminus ember
setup` (one root script, then the command again):

```sh
caminus ember agent install
caminus ember agent init resident --model MY_MODEL --endpoint http://127.0.0.1:8092/v1
caminus ember agent start resident --json
caminus ember agent send resident --stdin --json < goal.txt
caminus ember agent status resident --json
caminus ember ui
```

`install` uploads a stdlib-only, versioned zipapp over the existing SSH transport. It has no `--help` or dry run, and
it queues the new runtime for every running resident.
Goals and commands execute as the agent user. `start` enables an agent-owned
systemd user service; linger, provisioned by `caminus ember setup`, keeps it alive after
logout. `caminus ember setup` also creates the shared leases folder (`<bridge>/leases`,
setgid 2770) the `lease` tool and the human's GPU windows write. Stopping the
resident does not stop its inference server. Terminal workers
survive a resident restart, so long commands can be inspected rather than repeated.

### The panel: one chat, with overlays

`caminus ember ui` opens the conversation; there are no pages to switch between.
Everything else opens over it in the same bordered box (↑↓ move, Enter acts, Esc
closes; `q` never quits inside an overlay). The header names the agent, its
state and the goal; the footer shows the brain, the context in use against the
window (a bar that warms toward the compaction point), this goal's spend and
today's on a paid brain, the last reply's speed and anything waiting for you.

The composer sits below the transcript. Enter sends, Alt+Enter or Shift+Enter
adds a line, paste keeps Unicode and newlines. A plain message is delivered at
the agent's next step as a **nudge**; `/steer TEXT` redirects (see "The loop").
A message that starts with `/` is a command; `//` sends it as text instead.

| Key | Action |
|---|---|
| Esc | while the agent waits on a reply (also before its first word: a long prompt read, a paid model thinking), interrupt that turn: the call is closed, so the server stops generating, and nothing of it is kept. The activity line then says "turn interrupted" with no clock, and the goal waits up to two minutes for your message before it carries on by itself. Esc while a tool runs says there is nothing to interrupt. PgUp/PgDn and the wheel scroll the transcript |
| ↑ on an empty composer | pull back your newest message the agent has not read yet |
| Ctrl+R | earlier prompts containing the draft, newest first (as you typed them: `//`, `@` and `+` kept) |
| Home, End | with an empty draft: the top or the bottom of the history |
| Esc on the `/` or path menu | closes it; the text stays |
| Ctrl+N | a new goal; the draft stays and becomes its text, Esc goes back to the goal you were talking to |
| Ctrl+C | with a draft: clear it (Up brings it back); again, or with no draft: quit |
| Ctrl+X Ctrl+E | edit the draft in `$VISUAL` / `$EDITOR` |
| Ctrl+O | the layout: compact (a card per action, short previews) or everything (every card in full, the thinking, every gate run); your place in the history is kept |
| Ctrl+Y | how an open card shows Markdown, rendered (the default) or its source: an advisor's review and a report (a model's words, as a reply is), and a command's output that is clearly Markdown (two marks at line starts: a `\|` table over its `\|---\|` row counts two; a closed code fence, a `##` to `######` heading and two or more `> ` quote lines one each; and more than half of its lines are Markdown's own, so a log that prints one table stays as it is). Rendered, line breaks, `<tags>` and entities stay as written and links are plain text; other output, output nested more than 8 quote or list levels deep, folded cards and their previews always stay as they came. Dragging copies ([the mouse](ember.md#the-mouse-clicks-and-copying)); your place in the history is kept |
| Ctrl+T, Alt+↑/↓ | hold or scroll the live reply while it is written (a narrow terminal's box under the history; on a wide one the reply streams into the history, which PgUp/PgDn and the wheel scroll) |
| Ctrl+G, Shift+Tab, Tab | the goals overlay, the session switcher, and a waiting request (Tab answers it) |
| `!cmd`, `!!cmd` | `!` on an empty draft: a command in the agent's account (purple); `!` again: in your own shell on this machine (copper). The command and its output show in the chat as a card in the same colour (yours marked "my shell"; the last 32 KB of a longer output, saying so), and the typing box stays empty. The output also goes to the agent with the next message you send with Enter (not `/steer`), after your words, as it is (colour codes removed, not edited, so mind secrets in `!! env` and the like): each command you ran since your last message, in order, marked as yours (`!!` as your own shell, not its account), at most its last 200 lines or 16 KB (it says when it was cut). The typing box's title counts what waits ("+1 shell output attached to your next message"). Esc stops a working agent first, as always, and the outputs stay; with nothing running, Esc on an empty typing box drops them (the cards stay). A command that finishes after you switch sessions stays out of the session you switched to. The cards are this window's only: a new session or a restart of the UI starts without them |
| `@path`, `+path` | at the start of a word: `@` names a path, sent as plain text; `+` attaches the file, read as the agent (up to 64 KB each, at most 8); a missing file, a folder or a `..` path stops the message with what is wrong and keeps the draft. `@` only drops from a word that reads as a path (`@alice` stays). Both complete from the agent's own folders (Tab, the same menu as commands), relative to the folder it works in. `/` is for commands only |

While a reply is written, a bounded live box shows its thinking, the tools it
starts and the text so far, with Ember, the Caminus mascot, flickering beside
it; the durable blocks replace it when the turn lands.

| Command | Action |
|---|---|
| `/new [goal]`, `/goals` | start a goal, or open the goals overlay to pick one: Enter targets it, space shows it (with its plan; `v` opens the whole plan), `p` pauses, `r` resumes, `x x` cancels, Shift+↑/↓ reorders the queue |
| `/plan`, `/plan TEXT`, `/plan approve`, `/plan revise NOTE` | alone, the whole plan in a scrolling view; TEXT starts a plan-first goal (it explores read-only, proposes a plan and waits; the plan shows as a card above the composer); approve or revise answers a waiting plan |
| `/steer TEXT`, `/pause`, `/resume`, `/cancel` | steer, pause at the next step, resume, cancel |
| `/btw QUESTION` | a side question with no tools; nothing enters the goal |
| `/diff` | the goal's changes in its git repositories (new files included) |
| `/rewind` | pick "undo from step N on": files the edit tools changed from that step go back and the transcript is cut there (two presses; terminal side effects are not undone) |
| `/model`, `/effort` | the models overlay (every provider's models, windows, prices) and the reasoning level; a running resident takes them at its next turn |
| `/context`, `/memory` | what the agent's context holds, its brain, window and where compaction starts; its memory file, in a scrolling view |
| `/sim` | the SIM log: each harness change's prediction, what CI and the reviews showed, and the brain that wrote it (`caminus ember agent sim NAME --on/--off` switches it for a session; `--record` / `--observe` / `--export` from the CLI). The end-of-goal reflection that proposes a record is off unless the session asks: `caminus ember agent reflect NAME --on` (config `reflect`, default false) |
| `/studio` | what free time made (the shelf, the journal, the studio); the "while you were away" card shows on its own |
| `/panel` | the Caminus panel (models, servers, the cards) full screen inside Ember; Esc, q or e comes back to the chat as it was |
| `/compact`, `/remember TEXT` | compact now; add to memory |
| `/advisor [FOCUS]`, `/help` | the advisor reviews the goal now and the agent reads it before its next step (settings: `caminus ember agent advisor NAME`); the commands and keys |
| `/halt` | the emergency stop (`/halt clear` lifts it) |
| `/theme` | colours, with a live preview; `g` there cycles the symbol set (nerd, unicode, ascii) |
| `/sessions` (Shift+Tab), `/start`, `/quit` | the session switcher: a card per session (goal, time, cost, model, speed, GitHub account); Enter or a click switches; `n` or the "+ new session" card creates one on your setup's default local model (the one chosen for your cards; `/model` switches it); `x x` closes one (its service stops and its home is kept in `~/.local/share/caminus/removed-sessions`); `r` lists the closed sessions and Enter restores one (`caminus ember agent restore [NAME]` from a shell: no name lists them, `--dry-run` checks); `s` stops or starts one. `/start` runs this session's loop; `/quit` closes the UI (the agent keeps running) |

In the CLI only (rare, or about the machine rather than the conversation): `caminus ember agent export NAME GOAL`
(the goal as markdown), `caminus ember agent install` (a new runtime; running daemons take it between goals, and the
status line says "older runtime" until they do), `caminus ember ctx` (the model servers), `caminus ember audit` (the
audit log), `caminus ember jobs` (the agent's jobs), `caminus ember agent github NAME` (its GitHub account),
`caminus ember agent advisor NAME` (the advisor's model and budget) and `caminus ember agent heartbeat NAME now`
(free time now).

Custom commands: a markdown file `~/.config/caminus/commands/NAME.md` becomes
`/NAME ARGS` (front matter is dropped; `$ARGUMENTS` is replaced, else the
arguments are appended) and is sent as a message.

### Root requests and questions

A waiting request asks where you type: the composer becomes a prompt with the command (and why) or the question,
"1 of N" when more wait, and the time left. A root command or a GitHub hand-off offers Yes / No / "Tell it something
else", with No preselected; a question offers its choices (the recommended one marked and preselected) and "Answer in your own words";
a permission question (`ask_user` with `approval`) preselects nothing (Enter opens your own words) and its countdown says
"times out as NO in 12:30". The
arrows and Enter, or a digit, pick; the last option opens a line for your text (for a root command: a denial that
tells the agent what to do instead, filed as a steer). Esc leaves it waiting: a line above the composer says so, and
Tab, or the next request, brings it back. Yes runs the command under your sudo; the resident never runs root. The
transcript keeps one line for each: `⚿ root: CMD` and then `· yes` / `· no: TEXT` / `· timed out (no)`. A granted
repeat (the same command in the same goal, within 12 hours of your approval) is honoured by `caminus ember watch`;
`caminus ember answer ID denied "WHAT INSTEAD"` and `answer ID approved --grant --digest HASH` work from the command line.

Nothing waits on you. A pending request parks only the step that needs it: the
agent is told it is pending, works on what does not need the answer, and gets
the answer as a message (`wait` with `until message` sleeps until it arrives);
it cannot finish while a request is open. Timeouts: see "When you are away".
Desktop notifications announce what needs you (`CAMINUS_PANEL_NOTIFY=0`
turns them off). `caminus ember agent status NAME --json` lists, under `waiting`, the open requests this resident's
tools filed (`ask_user`, `ask_root`, `github_handoff`; read from the bridge request files themselves: goal, tool, id,
the question or command, `approval`, `ts`, `expires`), for an owner who drives the agent from the command line. A
request filed from the agent account's own shell (`ask-root`, `env-ask`) names no resident and is not listed there;
the panel and `caminus ember watch` show it. A request ends without an answer two ways: the agent's `withdraw` (it no
longer needs it), or your message that settles it, `agent send NAME --goal-id GOAL --steer --settle ID "TEXT"` (the id
from `waiting`; repeat `--settle` for more). Every id is checked before the message is filed, and each is settled after
it: the result says per id whether it was settled, or not (already answered, timed out, the bridge busy). A settled
request leaves the queue, the agent is told your message settles it (a compaction restates that note with your
message: The loop, below), and it is never a yes (a root command is not run). The same question asked again while it is open (the same goal, words and choices, case and spacing aside)
returns the open request instead of filing another; asked again as a permission question, the open one becomes one.
A `need_you` report says whether a panel is open on the session and whether its desktop notifications are on (the
panel stamps the bridge's `listening.json` while it shows one), so the agent is not told "your human is notified"
when nothing is listening.

Question tool arguments are rendered as the interactive question rather than raw
JSON. The chosen human answer remains in conversation history. Normal PTY CRLF
newlines render cleanly; control bytes in reviewed commands remain escaped.

The daemon polls without inference while idle or waiting for human answers.
There is no production step limit. Backend outages retain the goal and retry
with backoff. `ROBOTS.md`, the resident's `IDENTITY.md` and `MEMORY.md` provide
persistent instructions and memory; a SQLite journal records goals, tool calls,
results and messages. Completed actions are checkpointed. An interrupted terminal
with uncertain effects is reported as interrupted rather than blindly relaunched;
one whose worker was stopped (SIGTERM: it ends its command and records that) or
killed is reported as stopped, never as still running. SIGTERM stops the daemon
within about a second, also in the middle of a `wait`, a model call or a gate.
Context compaction summarizes bounded transcript fragments before continuing.

This is a Unix account, not a security sandbox.

## The loop

A goal runs as ticks. The runtime owns the boundaries a model tends to skip
under pressure, and the model owns the inside of a tick.

A message to a working goal is a **nudge** by default: it adds to the work in
hand and keeps the plan. `--steer` (or `/steer TEXT` in the panel) is the heavy
form: it supersedes conflicting instructions, voids the plan and may move the
goal, so it has to be asked for. Both are filed verbatim in a `steers` table
with their kind, as well as tagged in the transcript, so a compaction and the
finish report can quote the human rather than a summary of them. After a compaction it restates, after the summary,
the goal, then your messages, then its own notes, each part in its own budget (labels and separators count), so
neither a long goal nor a churning gate can crowd your words out; at most 23 KB in all (`RESTATE_MAX`, with the
headings, counts and the time stamp):

- the goal, up to 8 KB;
- your messages on the goal (steers, nudges, answers to its questions), word for word, newest first, as many as fit
  8 KB. One that does not fit is folded to its first line (160 characters) and an older one that still fits stays
  whole; the folded ones are counted, up to 2 KB of first lines and then how many more there are. No message is cut
  mid-text, except the newest when its text alone is longer than the budget (8 KB, or less on a small window, below):
  it keeps its head and says how much is not restated. The note that your message settled a request (`--settle`) is restated with that message (the CLI names the
  message in the settle), up to 1 KB of such notes per message and then their count; when you withdrew the message
  before the agent read it, the note stays the harness's and says so;
- the harness's own notes (gate results, nudges, cut-off warnings, a root command's or a hand-off's result) and
  peers' mail, newest first, in 4 KB plus what your messages left unused, with 1 KB of it kept for peers' mail when
  there is any; labelled as not your words. A root command or hand-off you approved, edited or denied is still you
  acting, though: it resets the plain-reply count and lifts an interrupted turn's hold, as your message does (a run
  under a standing grant, a timeout or the agent's withdraw does not).

Each compaction restates from the stored messages, not from the previous summary, so a message one compaction kept,
the next keeps, until newer messages of yours take its room; it replaces an earlier restatement in the history it
keeps. On a window the whole restatement does not fit, or would leave past the compaction trigger, it gets smaller
step by step: first the goal's copy goes (the conversation's first message keeps the goal whole), then every budget
above, the 8 KB cut threshold included, shrinks to half, a quarter, then nothing (headings and counts). Only a result
below the trigger is kept (a `/compact` needs only the window); past the last step the compaction gives up with an
error that says so, rather than compact again on every turn.

Each `compacted` event says what was restated, in `restated` (`caminus ember agent events NAME` lists them):

- after a summary (`tier: summary`): `owner_whole`, `owner_cut_ids` and `owner_folded`, the messages restated whole,
  cut, and by their first lines, each named by its inbox id, which stays the same from sending through every later
  compaction (`steer-N` for one from before that id was kept); `owner_unshown` the count not shown at all, `owner_cut`
  the characters cut; `goal_copy`, `goal_cut`, `notes_kept` / `notes_total`, `peers_kept` / `peers_total`,
  `settles_attached` / `settles_unattached`, `dropped_earlier`, `scale`, `chars`. Every `owner_*` key is there, empty
  when there is nothing to list. `owner_unshown` above 0 means some of your messages were not restated;
- after a trim, the tier with no model call that only stubs old tool outputs (`tier: trim`): nothing is restated,
  since nothing was summarized; `user_removed` counts the user messages (the goal, yours, the harness's notes) the
  trim took out of the history, and should always be 0.

`define_done` states what done looks like as something checkable, and `verify`
records what the check actually showed. `finish` is refused while the goal has
no check, while a steer is waiting, or when the check has not been exercised
since the last steer. `todo` keeps the goal's checklist (pending, one item in
progress, done) and what blocks it, pinned into every turn so it survives
compaction and shown above the composer (items in Qwen Code's or Claude Code's todo
shape, the list as `todos` and `content` and `status`, are taken as items, text and state; their `id`,
`activeForm` and `priority` are dropped with a note); `finish` wants every item done or what
is left named. `checkpoint` tars named paths before a destructive or
milestone-crossing action and `rollback` puts them back.

Before a graded goal completes, `finish` runs two checks. The **gate** is an
optional shell command given to `define_done` (`gate`), run as a terminal command
runs (in the agent's home, with the terminal's environment: `$WORKSPACE`, no model
key); a non-zero exit refuses the finish and its output becomes the next prompt,
naming any variable the gate uses that is not set there. The
**judge** is a fresh model call with no tools that sees the goal, the done check,
the human's steers, the root commands and GitHub hand-offs the human approved or denied (each with its exit code
and the tail of its output, flattened to one quoted line: their results are the harness's notes, not steers; a run
under a standing grant is listed as one the human did not see), and the recorded evidence, not the
agent's reasoning, and
answers met, not yet or wait. Not yet refuses the finish with what is missing;
after three in a row the advisor is asked what the agent should try differently,
and its advice goes back with a fresh set of tries (without an advisor, or past
its per-goal calls or daily budget, the goal pauses for you); wait means the work is done but its proof is still
running (a build, CI, a service starting): the agent is pointed at its `wait` tool,
and six waits pause the goal. The judge never declares a goal impossible: whether to
stop is the agent's call, and a blocked agent asks its human; a model that answers
"impossible" is read as not yet. An unreadable reply is asked once more, then
accepted unchecked. The judge runs on the
agent's own model in a fresh context by default (free on the local server); set
`judge_model` to `"advisor"` in the resident's config to use the advisor's model.

A reply cut off at the output limit runs nothing; the agent is told at its next
step and tries again in smaller pieces (three cut-offs in a row pause the goal).
Every turn's context states the reply limit, which model answers, and the measured
context use and distance to compaction.

The agent knows the time from a line like `[time: Wed 2026-11-18 00:41 EST]` (local time, to the minute) at the
end of a message. It comes with a goal's first message, with each message of yours (a nudge, a steer, an answer), with
the goal restated after a compaction, with the first tool result after a `wait`, a pause or a restart, and otherwise on
a tool result at most every ten minutes: about a dozen tokens each. The line is written into the message when the
message is stored and never changes afterwards, so the prompt cache keeps the whole history. The system prompt and the
tools carry no time.

The goal's gate (the shell check `define_done` names) also runs after every turn
that changed something (an edit, a write, a terminal command that is not
read-only), before the next model call; the agent hears only a change (the gate
starting to fail, with its output, or passing again). A per-turn run gets two
minutes: a gate that takes longer is off per turn for that goal (it still runs at
finish), and one slower than 30 s runs per turn at most every ten minutes.
`gate_each_turn false` turns it off.

The failure ledger keys a call by tool and arguments: a call that has failed
twice is refused before it runs and the model is told to change approach, and two
refused repeats of it pause the goal. The watchdog pauses a goal that spends
without moving — no progress for `idle_timeout` seconds, a prompt over
`token_budget`, the same call failing three times, the same call made seven times in a row, or three replies in a row cut
off at the output limit or three plain-text replies — and records why in the goal's error, where the panel
shows it.

Compaction has two tiers. When the context passes the threshold, old tool
outputs (outside the newest eight messages) are first replaced by a one-line stub
and the path of a file holding them, with no model call; a summary runs only if
that is not enough. A paid brain (remote, or through a key relay) compacts early,
at 38 % of its window down to 7.6 %, earlier for a model whose price rises past a prompt length ([Defaults in the
guide](ember.md#defaults); `paid_compact_threshold`, `paid_compact_target_ratio`); a local one at 85 % down to 20 %.

A plan-first goal (`send --plan`, `/plan TEXT`) explores before it changes
anything: `write`, `edit`, `checkpoint`, `rollback` and `ask_root` are refused,
and a terminal command runs only when every part of it is a read-only program
(`ls`, `grep`, `git status`, `sed -n '1,20p' FILE`, ...) with literal arguments:
a glob, brace, `$` or escape outside quotes could expand to a file named like a
flag, so it counts as a change, as does anything else unclear (`find . -name
'*.py'` and `ls "$WORKSPACE"` stay read-only). The agent files its plan with `propose_plan` and waits (`waiting_plan`, no timeout) until
`agent plan NAME GOAL approve|reject [--note TEXT]`.

The emergency stop: `caminus ember stop-all [--reason TEXT]` (`/halt`) writes a
STOP file in the bridge folder that only you can remove (`stop-all --clear`).
Every resident pauses its working goals after the current step, starts nothing
new, and ends the commands running in its terminals and any process its account
detached (TERM, then KILL ten seconds later); lifting the stop resumes nothing.

`--no-loop-gates` records `loop_gates false` for fixture agents that predate the
loop; real residents get the gates by default.

## Tools

Besides `terminal` (its `timeout`, 1 to 3600 seconds, kills a command that runs
longer and the result says so, as `sandbox`'s does; `yield_ms` only bounds how long
one call waits for output), `discover`, the loop's tools and the bridge
(`ask_user`, `ask_root`, `github_handoff`), a resident has:

| Tool | What it does |
|---|---|
| `read`, `search`, `edit`, `write` | Files without the terminal: numbered windows (`start`, `lines`); file names by glob and text by regex; exact, unique replacement (CRLF and mode kept, atomic); whole-file writes; edits return a diff |
| `todo` | The goal's checklist (see the loop) |
| `remember`, `history_search` | A one-fact note with its index line; full-text search over the agent's own past goals, results, journal and notes |
| `sim` | The SIM log when the session has it on (config.json `sim`, default on; `ember agent sim NAME --on/--off`): `record` a prediction before a harness change (problem group, change, rationale, predicted, eval context), `observe` it after CI and the reviews (observed, eval context, the prediction error if known), `list` the records with `history_search` finding them by text. Append-only: a recorded prediction is never rewritten; a second `observe` only adds the observation. Nothing automatic reads it, and the agent's tool has no export (the CLI has `--export`) |
| `wait` | Block without model calls until a time, a file, a port, a process, a terminal session or a message; a message, cancellation or new work ends it early |
| `delegate`, `collect` | A child resident: `delegate` starts one (task, `done_check`, `role`, `permissions` — read-only or a worktree for a writing child —, optional `repo`, `model`, `provider`, `cap_usd`, `max_steps`, `max_seconds`, and `wait`: false parks the parent while the child runs); `collect` settles the finished children and returns their structured reports (outcome, what each verified and skipped, steps, spend, and a writing child's changed files with the merge / discard commands) plus the ids still running. Children spend money and writing children create branches, so their caps are explicit |
| end-of-goal reflection | A graded goal that ends may get one extra model call (`REFLECT`) whose answer is a `proposed` SIM record a person reads. It is **off by default** (`config.json` `reflect` false): it costs a call per graded goal and its only product is a proposal, so the session opts in with `caminus ember agent reflect NAME --on` (`--off` turns it off; the running resident takes it at its next turn). It never runs with the SIM log off, in free time, or when the runtime was asked to stop |
| `machine` | GPUs, memory, disk, load, the model servers, its sessions, peers and leases |
| `lease` | A visible, expiring claim on GPU cards and memory, checked against the human's GPU windows; a claim, not a lock |
| `report`, `budget`, `schedule` | fyi or need_you to the human; what the goal has used and has left; park the goal and wake it later |
| `withdraw` | End one of its own pending requests (`request`: the id its pending result gave; `reason`) when it no longer needs it; an answer that came first wins |
| `web_search`, `web_fetch` | Search through [ddgs](https://pypi.org/project/ddgs/) (in the agent's Python, which `caminus ember setup` fills: [ember.md](ember.md#where-things-live)); a page or a PDF as readable text (retries, cache, arXiv papers: [the web tools](ember.md#the-web-tools)) |
| `sandbox` | Code the agent did not write or does not trust (exploit proofs of concept, CVE reproductions, unknown repositories, install scripts) in a [bubblewrap](https://github.com/containers/bubblewrap) box: nothing of the agent's home, `/usr` and `/etc` read-only, a private `/tmp`, no GPUs, no D-Bus, display or host services, no capabilities. `folder` is mounted read-only at `/work` (refused: a resident's workspace or its state, the account home, a hidden folder of the account, a folder holding the token); `/box` (`boxes/GOAL` in the workspace) is writable, kept across the goal's sandbox calls and removed when the goal completes or is cancelled (a paused or failed goal keeps it, since it can resume). No user namespace can be made inside (`--disable-userns`). No network unless the call names `hosts`: then a proxy outside the box allows HTTPS (port 443) to those names and their subdomains when every address is public, and each connection shows as an event and in the card's expanded view (one made after the last poll, when the goal ends). Limits per call: `timeout` (600 s, at most 3600), 4 GB, half the CPUs, 512 processes (config.json `sandbox`: `memory_mb`, `tasks`, `cpu_percent`, `limiter`) through a user systemd scope, else rlimits; `/box` at most 4 GB on disk (`disk_mb`, checked every 2 s) and the tmpfs `/tmp` and `/run` at most the memory limit; going over kills the box and the result names the limit. The connection log keeps 1000 connections per box and a result returns at most 50 new ones (`connections_more` counts the rest). Polled like a terminal session |
| `browser` | Headless Google Chrome (or a Chromium that is not a snap) in the goal's sandbox box, over the DevTools protocol: `open` (`url`; `allow`: more `host:port` names), `snapshot`, `click` (`ref`), `type` (`ref`, `text`), `select` (`ref`, `value`), `press` (`key`), `scroll` (`direction`, `amount`), `back`, `eval` (`js`), `screenshot` (a PNG in `outputs/GOAL/screenshots/`, outside the box, kept after the goal; the result says to look at it with `read` when the brain can see images, else it is for the human), `console`, `close`. Downloads land in the box's `downloads/` (a note says so) and are copied to `outputs/GOAL/downloads/` when the goal ends (regular files only, at most 512 MB). One browser per goal, kept across calls and closed with the goal's box; its profile and downloads are in the box. The page reads as a snapshot: its accessibility tree as indented lines (role, name, value) with refs (`e5`) for the controls, capped at 250 lines; page actions return the new one. Chrome's own sandbox is off (bubblewrap is the sandbox); the box adds Chrome's install folder read-only. Network through the box proxy's web mode: any public address on any port, logged; a LAN, loopback or link-local address, or this machine, only when a call named that `host:port`: opening a URL whose host is `localhost` or an address names it; a DNS name that resolves to the LAN needs `allow` (a page could steer the agent to one). It refuses to type into a password field (`type`, or `press` of a printing key while one, or a frame of another site, has the focus), and the refusal and the prompt say this is a rule, not a limit of the browser: no password is sent any other way (terminal, curl, eval); a login goes through `ask_user`. `eval` is not guarded. After a refused browser call, the turn's later page-changing browser calls (`open`, `back`, `click`, `type`, `select`, `press`, `eval`) are skipped, each with a `skipped` result (not counted as a failure). Alerts are accepted, confirm and prompt dismissed. Before `define_done` and in plan mode it may open, snapshot, scroll, go back, screenshot and read the console; `click`, `type`, `select`, `press` and `eval` wait. No time limit: it lasts its goal, and by default closes itself after 30 minutes without a call (config.json `sandbox`: `browser_idle_s`, seconds; `0` keeps it open until the goal ends; [Defaults](ember.md#defaults)); the sandbox's memory, CPU, process and `/box` disk limits apply through a user systemd scope; without one (the rlimit fallback) the browser has no memory limit, since Chrome does not start under an address-space limit. Not offered when no such Chrome is installed |
| `advisor` | A stronger model's advice, within the owner's limits (below) |
| `mcp__SERVER__TOOL` | Tools from the agent's MCP servers (below) |

A tool result past about 8K tokens has its large text saved under `~/outputs/`;
the model gets the head, the tail and the path. Web pages, search results and MCP
results are marked as data, never instructions.

What counts as a failed call is fixed here because it feeds the repeat-failure
watchdog (three repeats of the same failure pause the goal): a result carrying
`error`, a non-zero `exit_code`, or `ok: False` — except a result that carries
`waiting`, which is never a failure (the judge's `wait` result is the one
producer: waiting on a person is not the harness failing). So `ok: False` means the call
FAILED. A tool whose normal answer is a neutral no-op (nothing to cancel, already
answered) must answer `ok: True` or carry no `ok` key at all — `ok: False` is not
a way to say "nothing to do" (#383 review). A tool that adds a result shape
outside this table should say which arm it belongs to.

## Memory

`STATE.md`, `MEMORY.md` and `notes/` are in [the Ember guide](ember.md#its-memory).
`STATE.md` is asked for near compaction, so it is what the agent reads after a
compaction or a restart. An older, longer `MEMORY.md` is copied whole into
`notes/memory-before-index.md` the first time it is seen. Answers to questions stay
in the goal's transcript; nothing is written to this memory automatically (`caminus ember answer` and `watch` append to the
account's `~/MEMORY.md`, a different file).

## Free time

With no work queued, a resident has free time: it settles in, reads its journal and
notes, and follows what interests it (research, writing, making things in
`~/studio`, tending up to three projects), writing a short intention as a todo and a
journal entry before it stops. It is never graded. Work preempts it at once; a
nightly dream consolidates notes. On the local server it works in the full context
window: before a stretch overwrites the human's conversation, the prompt cache
parks it to disk and the human's next request restores it. `caminus ember agent
heartbeat NAME on|off|status|recap|now`; the recap is the "while you were away" line, and `now` starts a stretch at once. A stretch ends at `--stretch-minutes` (30 by default); `--stretch-steps N` adds a
step limit (0, the default, means none); `--rest-minutes` sets the rest between stretches and `--budget-usd` the daily allowance.
On a remote model free time spends its own allowance (`free_time.budget_usd`,
0.50 USD a day by default).

## When you are away

Nothing waits on you. A question you have not answered within `question_timeout`
(900 seconds by default; free time uses its own shorter window) while you are at the
screen, or by `question_timeout` after you come back when you were away (at most
`question_away_max`, 8 hours; how away is judged: docs/specs/spec-ember.md §9; a message you send, from the panel or
`agent send`, counts as being there for `question_timeout`), is withdrawn by the
resident itself, never answered in your name, and the agent carries on: with the
advisor's pick when an advisor is configured, else with the option it recommended,
recording the choice in `STATE.md` and its finish. Silence is never approval: a
permission request (an irreversible change, an action in your name, spending money;
`ask_user` with `approval`) that times out is a no, and an unanswered root request
is not run. Each one is recorded (`question_unanswered`, `root_unanswered`), and you
can steer the goal when you are back.

## Brains: providers, models and effort

A resident's brain is any model its providers serve. A provider is an endpoint the agent can reach: the local
Caminus server, or a paid API through your key relay (the agent never holds the key):

```sh
# relays and providers: see Paid brains (ember.md)
caminus ember agent models NAME --refresh        # what each provider serves: window, output cap, effort levels, prices
caminus ember agent model NAME zai-org/GLM-5.2   # pick one (provider/id when two serve it)
caminus ember agent effort NAME high             # among the levels that model offers
```

A session's `/model` also lists the local server it talks to (as `local`, once that server answers as Caminus), and a
session the switcher creates keeps every provider of the session it was opened from, that session's own brain among
them, so providers are added once, not per session.

Relays, their key files, daily caps and which models each allows are in [Paid brains](ember.md#paid-brains); `relay status`
shows each relay and today's spend. In the panel, `/model` opens the list (Enter picks) and `/effort LEVEL` sets the depth;
a running resident takes either at its next turn.

A paid brain compacts early ([Defaults](ember.md#defaults)); a local one at 85 % down to 20 %.

## The advisor and two brains

The advisor (a stronger model the agent can consult, with a daily cap and calls per goal) is set up in
[Paid brains](ember.md#paid-brains).
`caminus ember agent fallback NAME
--model ... --endpoint ...` adds a second brain used only while the local server is
down, with its own daily allowance. Every failed or refused remote call is recorded
in the resident's `failures.jsonl`, and so is an error a backstop caught and the turn went on past (`who`: `spend`
for a spend ledger, `ledger` for the repeat-failure count, `reflection` for a reflection's own event, `sandbox` for
the downloads kept at a goal's end; `place` names the caller).

## MCP servers

`caminus ember agent mcp NAME add SERVER [--env KEY=VALUE] -- COMMAND ARGS...` adds a
Model Context Protocol server (stdio); `mcp NAME` lists them (environment values are
never printed), `mcp NAME remove|off|on SERVER`. The client speaks the stateless
2026-07-28 revision and falls back to the `initialize` handshake for older servers.
A server starts on first use and stops with the agent; its log is
`~/mcp-logs/SERVER.log`. Example, a read-only GitHub server:

```sh
caminus ember agent mcp NAME add github --env GITHUB_PERSONAL_ACCESS_TOKEN=... -- \
  github-mcp-server stdio --read-only --toolsets=repos,issues,pull_requests
```

## Discover before building

The resident prompt authorizes routine reversible work with the account's shell,
web access, installed browsers, user-level software and scheduled jobs, subject
to the human's goal. It explains the root and question bridges, persistent PTYs,
memory and shared-resource rules. Read the authoritative prompt in
`python/caminus/ember/resident/prompt.py`, or print it with the current account and
workspace values:

```sh
caminus ember agent prompt resident
caminus ember agent discover resident --json
caminus ember agent discover resident --topic commands --query 'ocr pdf' --json
caminus ember agent discover resident --topic packages --query tshark --json
caminus ember agent discover resident --topic containers --json
```

These commands work before initialization and also accept `--local` for the
current account. They never call the model. Each new goal automatically receives
one discovery snapshot before its first model turn. That snapshot is saved in
the conversation and journal, so retries do not reinsert it and changing RAM or
disk readings do not continually alter the system-prompt prefix.

The model's `discover` tool provides focused hardware, command, web, image,
document, networking, development, Python, container and package information.
Overview inspects metadata without launching discovered programs, importing
third-party modules, reading user documents, contacting the internet or
initializing GPUs. Python results describe the current interpreter only.
A commands query ranks the programs on PATH by the words that hit a name or
its man-page line (read through `apropos`, offline; a rare word counts more
than a common one, and "a" or "to" beside real words is dropped), so "ocr" finds
`tesseract`; a short table in `discovery.py` adds the words man pages miss
("video" and "audio" for `ffmpeg`). Container queries explicitly use a local
Docker socket or local podman; package queries read installed status and cached apt policy. These catalog queries have a
three-second timeout and a bounded returned output. No image is run or pulled,
and no package is installed or index updated by discovery.

The prompt requires checking these capabilities and a tool's documentation or a
small relevant smoke check before building or installing an alternative. Presence
is labeled as metadata, not proof of working functionality or an exhaustive scan
of every environment. The model may use apt; system installs and index updates
requiring root go through `ask_root` with exact commands and the effect and undo
plan. A task's explicit offline or installation restrictions still apply.

## Scriptable oneshot testing

Daemon and oneshot call the same runtime and tools. `once` submits a goal and
waits for its result. If a daemon already owns the loop, it queues and observes
that daemon. `--jsonl` streams goal events followed by a result record; `--json`
returns a result object. Goal text can be positional, `--goal TEXT` or stdin.

```sh
caminus ember agent once resident --stdin --jsonl --max-steps 12 --max-seconds 120 < goal.txt
caminus ember agent events resident --after 0 --json
caminus ember agent once resident --goal-id GOAL_ID --json
caminus ember agent cancel resident GOAL_ID --json
```

`caminus ember agent stream resident` prints NDJSON for the reply being generated:
one line per change, the first line of a turn carrying the whole text (`reset`)
and later lines only the suffix, then a `done` line when the turn lands. It is
what the panel's live tail reads; `--once` prints the current snapshots and
exits, and `--seconds N` bounds a wait. Nothing it prints is durable.

Test budgets are optional, persist with the goal, and pause further actions;
they are not a hard process timeout for already running terminal jobs. `cancel`
sends TERM to the goal's terminal sessions. Root and clarification waits survive
process exit. Resuming uses the same goal and pending action, without submitting
the original command again. Finished or cancelled goals cannot be replayed.

Cancellation withdraws the goal's pending `ask_root` and `ask_user` requests. The CLI and panel recheck the
exact reviewed request under a shared lock before approving it, then save an
execution claim before starting sudo. A claim that wins before cancellation is
already committed; cancellation reports its ID and does not erase its result.
An interrupted claim requires human inspection and is never automatically rerun.
Scripted root approvals need `--digest` ([the contract](specs/spec-ember.md#7-the-tui-caminus-ember-ui-and-the-scriptable-cli)).
Interactive approvals display terminal controls and Unicode formatting characters
as visible escapes in commands, reasons and request metadata. The displayed
escaping does not change the raw command bound to the reviewed digest.

| Exit | State |
|---|---|
| 0 | completed |
| 20 | waiting for human clarification |
| 21 | waiting for human root approval |
| 22 | paused by a test budget |
| 23 | cancelled |
| 24 | waiting for an unavailable model |
| 25 | waiting for a plan's approval (`agent plan NAME GOAL approve\|reject`) |
| 1 | error |

For CPU fixtures or agentic tests in an isolated local home, every command also
accepts `--local`; this selects the same implementation without SSH. Initialize
each scratch agent with an isolated `--home` and `--bus`. Remote operation remains
the default. Credentials, when needed, are read from the configured environment
variable, not saved in config.json. The user service reads an optional
`~/.config/caminus/agents/NAME.env` owned by the agent account.

## Peer communication

Initialize each named resident, normally with the same local mail bus:

```sh
caminus ember agent init reviewer --model MY_MODEL --endpoint http://127.0.0.1:8092/v1
caminus ember agent start reviewer --json
caminus ember agent peers resident --json
caminus ember agent message resident reviewer --text 'Inspect the test results.' --json
caminus ember agent mail reviewer --after 0 --json
```

The model has `peers` and `send_message` tools. Mail records the sender, recipient,
sender goal, optional recipient goal and reply linkage. Without a recipient goal,
delivery creates a new goal; with one, it queues steering input for that goal.
Offline mail persists. The recipient commits delivery before acknowledging it,
so recovery cannot create duplicate goals. Recovered sends reuse the action ID.
Messages to finished goals are retained with a delivery error; send a new goal
instead. Human waits stay paused when peer messages arrive.

`--reply-to MESSAGE_ID` links a reply. `--recipient-goal GOAL_ID` directs it to an
existing goal. Use `--stdin` instead of `--text` for scripts. `mail` exposes
delivery status and errors; `events` exposes received messages.

The default bus is `~/.local/share/caminus/agents/mail.sqlite3`; `init --bus PATH`
selects another. Names cannot silently register a different home on the same bus.
This is communication between residents sharing a Unix account. Sender names
provide attribution, not authentication against processes with the same UID.
Peer messages are data, cannot approve root, and do not override the human's goal.
Separate Unix accounts or remote-machine routing are not implemented.

## Compare Qwen Code and the resident

`benchmarks/resident_compare.py` gives both CLIs the exact same goal bytes and
copies the same seed files into a fresh workspace for every run. It alternates
order, records wall time for each agent invocation and runs an independent
verifier afterward. A zero exit code with wrong files fails. Timeouts, waiting
states and failed setup remain failures. Speedup is emitted only if every run
passes correctness; median times of passing runs and success counts are retained.
The default is three runs per harness.

The included `benchmarks/cases/resident-report` task checks a CSV-to-JSON program,
including exact decimal arithmetic, rounding, quoted Unicode fields, bad input
and preserving existing output on failure. The verifier runs outside the working
directory. Agents should not receive the verifier as part of their prompt.

Provide JSON argv arrays with `--qwen-argv` and `--resident-argv`. The goal travels
on stdin; the process working directory is the fresh workspace. `{workspace}`,
`{run_dir}` and `{goal_file}` are literal argv placeholders. Optional
`--qwen-prepare` and `--resident-prepare` perform setup outside the measured
interval. For the resident, initialize its home at `{workspace}` in preparation
and then run `once --stdin --json` against that home. Use a separate mail bus for
each run. Do not attach to a production daemon for this comparison.

`--profile FILE` records the model, endpoint, actual context, sampling, output
budget, reasoning mode, hardware and client versions/configuration used by both
CLIs. Configure both clients to match; the runner does not force provider flags
or certify a caller's profile. Disable unrelated advisors and fallback providers.
The harness system prompts and tool interfaces will differ by design. Report
those settings and cold/warm server-cache conditions with any timing claim.

```sh
python -I benchmarks/resident_compare.py --help
python -I tests/ci_cpu.py --scratch build/resident-cpu --only env,resident,resident_compare
```

Model-backed comparisons must run through the repository GPU guard in an agreed
window. The comparison runner never starts, stops or preempts the model server.
Its timeout terminates only the CLI's process group; durable resident terminal
workers may need an explicit goal cancellation afterward. CPU fixture tests
validate the comparison procedure, not live-model speed or correctness.

The model's output-limit stop reason pauses a goal instead of reporting it
completed or executing partial tool calls. Increase its output budget and resume
that goal. Malformed tool arguments become durable tool errors so the daemon can
continue working rather than restart on the same action.

Context management counts the full prompt, including the system and tool schemas.
`agent init --compact-threshold .85 --compact-target-ratio .2` starts compaction
at 85% of the configured context and requires the resulting prompt to fit within
20%. It may compact earlier to reserve the next response. Recent assistant/tool
groups are retained together when they fit; larger observations enter the summary.
The original goal remains pinned. An oversized goal or persistent memory pauses
the run instead of sending a request that cannot fit. Compaction events record
the before/after token counts and targets. Every generation also reserves output
room against the model window.
`--compaction-model` selects a summary alias on the same endpoint; a no-thinking
alias can summarize without using the summary budget for hidden reasoning.

## Spend, updates and the demo

The relay stops at its daily cap (HTTP 402) and refuses a model it cannot price; the agent then waits for the next
day or another brain. Every priced turn is metered per goal and per day, cached input at the provider's cache price
(`agent status` reports `spend_today` and `spend_goals`; the panel's status line shows this goal's and today's).

`caminus ember agent update NAME` installs this caminus's runtime: the resident applies it between goals
(`--now`: at the next step), restarts its own service and reports the new version in its heartbeat (`--wait SECS`
waits for it). The panel's status line says "older runtime" until then.

`tools/ember_demo.py` runs all of this on a scripted model in a scratch home (no agent account, GPU, server or key):
the quickest way to see the chat.
