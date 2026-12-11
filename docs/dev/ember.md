# Ember for contributors

How Ember, the agent environment, is built, where each piece lives, and how to test a change. Users: [the guide](../ember.md).
The contract (users, transport, bridge, audit, jobs, sessions, servers) is [spec-ember.md](../specs/spec-ember.md).

## The shape

Two users, three processes, one shared folder:

```
owner (you)                                   caminus-agent (the resident's account)
-----------                                   --------------------------------------
caminus ember ... ── SSH (your key, localhost) ─▶ ~/bin/caminus-agent  (a stdlib-only zipapp)
caminus ember ui (Go panel) ─ reads/streams ────▶   └─ resident daemon (systemd --user): the loop
caminus ember relay (systemd --user) ◀── HTTP ───   the brain calls (paid APIs; the key stays with you)
        \                                          /
         └── /srv/caminus-env-bridge: req/ res/ notes/ leases/ STOP ──┘   (root:caminus-env)
```

- **Owner side** (`python/caminus/ember/`, `python/caminus/cmd/ember.py`): setup, the SSH transport, the root bridge, the
  audit log, jobs / sessions / servers in the agent's account, the key relay. Runs as you; may import anything in
  `caminus`.
- **Agent side** (`python/caminus/ember/resident/`): the resident. Shipped as a zipapp holding only this package, so it
  imports nothing outside it and the standard library (a test fails if it does). Runs as `caminus-agent`.
- **The panel** (`panel/ember*.go`): the chat. It talks to the resident only through `caminus ember agent ...` over SSH
  (status, a streamed event feed, actions) and to the bridge for root requests.

## Module map

| Owner side | |
|---|---|
| `cmd/ember.py` | every `caminus ember` subcommand: setup, status, run / shell, the bridge (reqs, answer, watch), jobs, sessions, stop-all |
| `ember/provision.py` | the root setup script (safe to rerun, checks itself) |
| `agent_side.py` | what setup puts in the agent's account without root: ask-root, env-ask, its venv (the package set is `resident/discovery.py` `AGENT_PACKAGES`, which the prompt names too) |
| `ember/runner.py` | the SSH transport: one ControlMaster connection to `caminus-agent@127.0.0.1` |
| `ember/bridge.py`, `approval.py` (resident) | root requests: the agent files, only the owner answers; decisions serialize with withdrawal |
| `ember/audit.py` | the owner's audit log (one JSON object per line) |
| `ember/agent_host.py` | builds the zipapp and addresses the resident over SSH (`caminus ember agent ...`) |
| `ember/relay.py` | the spend-capped key relay (anthropic, deepinfra, mistral, meta, opencode-go), its ledger priced by `resident/model.py`'s `row_cost` (an OpenCode reply's own `usage.cost` where it gives one, the Go allowance kept beside it); `relay install` runs a frozen copy of its code as a user service |
| `ember/jobs.py`, `sessions.py`, `serve.py`, `ctx.py` | detached jobs, tmux sessions, model servers and context budgets in the agent's account |
| `ember/prompt.py`, `share/harness/ember/ROBOTS.md` | the account's instructions (`~/ROBOTS.md`) |

| Agent side (`ember/resident/`) | |
|---|---|
| `runtime.py` | the loop: ticks, tool dispatch, the per-turn gate, compaction, the watchdog, updates |
| `store.py` | SQLite: goals, the conversation, actions, the inbox, the event stream the panel reads |
| `prompt.py` | the system prompt (what the agent is told; keep it true to what `runtime.py` enforces) |
| `model.py`, `brain.py`, `catalog.py` | transports (OpenAI-compatible, Anthropic), primary + fallback brains, the model catalog and prices (the built-in tables: Anthropic's `PRICES`, Meta's `META_PRICES` with the long-prompt tier of Muse Ember (Meta); Meta lists ids only, so `catalog.META_MODELS` holds its documented windows and levels; an OpenCode plan's list gives everything, and `catalog.transport` reaches each model through its native API under the plan's root; `brain.Brains.free_brain` keeps free time off a plan unless `free_time.on_plan`) |
| `advisor.py` | the advisor (a stronger model the agent consults) and the eyes (`Eyes`: one vision call per image a brain without vision reads, its description returned as the read's result); each its own daily ledger |
| `judge.py`, `planning.py` | the finish judge (met / not yet / wait; it never declares a goal impossible), plan-first goals |
| `terminal.py`, `files.py`, `web.py`, `mcp.py` | persistent PTY jobs, read (text, and images by their headers: `model.py` sends them) / search / edit / write (search: ripgrep only narrows the files, and only for a plain literal with `rg -F`; the stdlib matches, so both give one result), the web tools, MCP servers |
| `sandbox.py` | the `sandbox` tool: a terminal job inside a bubblewrap box (what it sees, the allowlist proxy (and its web mode, the browser's) and the bridge inside it, the limits and which one hit, the goal's box folder and its removal) |
| `browser.py` | the `browser` tool: Chrome in the goal's box as a box job (`request.json` `browser`; the box proxy in its web mode, Chrome's install folder bound read-only, no time limit, no address-space rlimit), its `Driver` thread in the worker on the DevTools pipe (fd 3 / 4: requests by id, a reader thread for every event: console, dialogs, new tabs, loads), the actions handed over through the job's `control/` and `ack/` files by action id, the accessibility-tree snapshot and its refs, the password refusal, screenshots in `outputs/GOAL/` and the downloads copied there at goal end (`keep`, from `sandbox.end`), and finding a Chrome that is not a snap (the tool is hidden without one). Every connection rides on the tool_result event's `panel` field, not in the model's result |
| `memory.py`, `freetime.py`, `agenda.py` | notes, the index and its archive, STATE.md and history search; free time and dreams; report / budget / schedule |
| `language.py` | the owner's language (issue #354): the session setting (`agent language --to`), the letters of your goals when unset (one script at DERIVE_SHARE=.6, across the first eight, prose only; Latin names no language because it holds several, so the default stands until `--to`; Han and Kana are pooled only when one of them is the largest single script (two minorities cannot outvote a third), and the pool names Japanese when it holds hiragana — Japanese grammar, so any Japanese prose has some — or when katakana is the pool's majority (a goal written only in katakana is still Japanese), which keeps a Chinese goal that carries a katakana loanword Chinese), the script census of a reply that leaves fenced code and `code` spans out (a unit is one character in Han or Kana, one word otherwise; a quoted span of three units or more is a citation and leaves the census, unless its dominant script is the owner's own — their words in quotes), a language name looked up by its exact spelling, its ISO code, or any whole word of it (Unicode words, so `中文` and `Español 中文` both name Han), the `language_drift` event with the brain that wrote it, and the one-per-three-turns nudge; `prompt.py` names the language |
| `sim.py` | the SIM log (issue #341): one append-only event per harness change (prediction before, observation after CI, a `proposed` record from a reflection), the brain that wrote it, the per-session switch the prompt and the tool follow, and the CLI's JSONL export (the agent's tool has no path). The end-of-goal reflection that proposes a record is off unless the session opts in (`agent reflect --on`; config.json `reflect`, default false), since it is a paid call per graded goal whose only product is a proposal. It runs after the completion transaction and outside the run loop, so a failure there is an event and never an unfinished goal; each attempt is bounded whole (`reflect.TIMEOUT`, 60 s: a worker thread with `Model.abort()`), so a hung endpoint holds the loop's slot for at most two attempts, and the stop flag ends it sooner |
| `reflect.py` | the end-of-goal reflection: `maybe` asks the brain for one `proposed` SIM record after a graded goal (off unless the session opts in), `brief` builds the evidence it sees, `_judge`/`_episode_start` keep a reopened goal's earlier episode out of it, `_bounded` gives each attempt a whole-call bound on a worker thread that `Model.abort(thread=)` closes, and `_unpriced`/`_charge_estimate` price an abandoned call as a bound |
| `housemate.py`, `leases.py`, `mail.py` | waiting without tokens, machine facts, GPU / memory leases, peer mail |
| `btw.py`, `diff.py`, `export.py`, `outputs.py` | `/btw`, `/diff`, `caminus ember agent export`, spilling big outputs to files |
| `cli.py` | the entry point every mode uses (`once`, `run`, `send`, `status`, `stream`, ...) |

| Panel (`panel/`) | |
|---|---|
| `emberui.go` | the program: flags, the model, update routing, the window title |
| `emberchat.go`, `embergroup.go` | the transcript (compact view, cards), the live reply (in the transcript at 160+ columns, with the reasoning's last lines until its words start; else the thoughts box under it), the side panel (tasks, now), the task / now line |
| `emberhead.go`, `embermarkdown.go`, `emberthoughts.go` | the header and its expanded goal (`headState`), the Markdown rendering and the cards' drawings (`chatMarkdown`, `wrapCache`), the thought box's chains |
| `embercomposer.go`, `embersteer.go`, `emberselect.go` | the composer (`composeBox`: the draft, shell mode, recall, the slash and path menus), steering (interrupt, pullback, rewind), the mouse: select to copy anywhere on the screen, and a click (a release without a drag) |
| `emberquestion.go`, `emberbridge.go`, `emberroot.go` | approval cards and the overlay, questions, the root bridge and grants |
| `emberresident.go` | talking to the resident (status, stream, actions; panel controls go to the audit log) |
| `embergoals.go`, `embermodels.go`, `embersessions.go`, `emberstudio.go`, `emberpages.go` | the overlays |

## Rules a change must keep

- The resident package stays standard library only and self-contained (the zipapp holds nothing else).
- The agent never holds root or a key: root goes through the bridge and runs under the owner's sudo; paid brains go
  through the owner's relay.
- Nothing waits on the human: a question times out to the advisor's pick or the recommended option, a permission or
  root request to no ([the rules](../resident-agent.md#when-you-are-away); the panel mirrors `approval.wait_left` in
  `questionLeft`, `panel/emberquestion.go`).
- The prompt says what the runtime does. When you change a refusal, a limit or a guard, change `resident/prompt.py`
  (and the docs) in the same commit.
- Agent freedom: guards stop spending without progress; they do not decide what the agent may want. Free time is
  never graded and never paused by a loop guard.
- An OpenCode plan (`catalog.OPENCODE`) is a client the plan expects: every request carries the conversation's id
  (`x-opencode-session`: a goal's own, random, kept in its `session` column; a side call gets a fresh one) and
  `model.USER_AGENT`; the relay refuses a request without the id before it goes upstream; a 4xx from the plan stops
  the goal, never a retry loop (`runtime`); background work (free time) stays off it unless the owner opts in
  (`free_time.on_plan`): `brain.free_choice` is the one rule, for the daemon and for the owner's status alike, and its
  plan half `brain.plan_allows` for a side call made for a free-time goal (the advisor's). A new background caller asks
  them too.
- No GPU in any env test; the env suites are CPU only.
- A speed shown for a local Caminus brain is the engine's own: the reply's `timings` (`model.engine_speed`; the brain is
  Caminus when its `/props` names the engine, `catalog.caminus_props`) and, while a reply streams, `/caminus/status`
  (`cli._engine_live`, reading it through `catalog.decode_tps`, which `caminus ps` uses too). Ember's own estimate
  (`model.estimated_speed`) is for every other brain, llama-server included, and the panel labels it (`replySpeed` in
  `panel/emberresident.go`). Another brain's speedless reply drops an engine record (`runtime._throughput_note`).
- A brain's window is `catalog.window`, the one figure status (and so the panel) and compaction (`Model.context_size`)
  read. A local brain's is its server's `/props` n_ctx now (`catalog.local_window`, `catalog.props_window`): `caminus
  serve` sizes it per mode (262K native, 1M long), so a stored `context` (a catalog or sibling figure copied at `/model`
  or `create`) is never a limit, only a fallback while the server says nothing. The owner's limit is `context_cap`
  (`init --context` on a local server); `/model` and `create --model` drop it with the brain. A paid brain keeps its
  stored `context`. A running daemon asks again every `model.WINDOW_TTL` seconds and after a failed connection, and a
  lookup that learns nothing keeps the figure it had. Status says `null` only when nobody can say; the panel then shows
  the tokens in use alone, never `N/0`.

## Memory

What the agent sees is in [the guide](../ember.md#its-memory); the rules and their reasons are in
`resident/memory.py`'s docstring and comments.

- **Limits.** `INDEX_CAP`, `INDEX_WARN` (80 %) and `LINE_CAP` live in `memory.py`. The `remember` and `history_search`
  descriptions in `runtime.py` and the memory paragraph of `prompt.py` state them, so change all three together.
- **No note is lost.** No write to MEMORY.md may leave a note file the old index named in neither the new index nor
  `notes/index-archive.md`: eviction, a re-save (a merged line naming other notes stays) and `Memory.tidy` all keep it.
- **Tests.** `test_resident.py`: `test_a_nearly_full_index_warns_in_the_context_and_in_remember`,
  `test_tidy_rewrites_the_index_and_keeps_every_note_reachable`, `test_history_search_finds_past_goals_journal_and_notes`.

## Testing

```sh
python -I tests/ci_cpu.py --scratch DIR --only env,resident,resident_discovery,resident_compare,env_setup_e2e,emberlab
(cd panel && go vet ./... && go test ./...)
python -I tools/ember_demo.py            # the chat on a scripted model in a scratch home: no account, server or key
```

- `tests/ember/test_env.py`: the owner side (settings, the SSH argv, the bridge, the audit log, the setup script).
- `tests/ember/test_resident.py` `Sandbox`: real boxes with small limits (the home and token unreadable, writes outside
  `/box` refused, no network without hosts, an unlisted host refused, no GPU devices, no user namespace inside, each
  limit killing and naming itself, an unreadable folder the box left removed without stopping the loop, the capped
  connection log); it skips, saying why, where bubblewrap cannot make user namespaces.
- `tests/ember/test_resident.py` `Browser` (and the `test_browser_*` runtime tests): real Chrome in a box against
  local fixture sites (`site()`), no other network: open, snapshot, type, select, click; the password refusal; a local
  port reached only once named; the box, the profile and Chrome's process tree gone at goal end; only the fixture in
  the connection log (Chrome's own traffic off). They skip, saying why, with no usable Chrome or under an
  address-space limit (`ulimit -v`): Chrome does not start under 4 GB of address space, so bound them with a memory
  cgroup instead (`systemd-run --user --scope -p MemoryMax=4G`).
- `tests/ember/test_resident.py`: the resident against an in-process OpenAI-compatible fixture (`Endpoint`, scripted
  replies; its judge says met unless a test queues a verdict). Most behaviour tests live here: add one per fix, named
  for the behaviour.
- `tests/ember/test_setup_e2e.py`: setup from a clean account to the first reply against a stub brain, through the real
  SSH path. It creates a Unix account with sudo, so it runs only with passwordless sudo and `CAMINUS_E2E_ROOT=1` (CI);
  anywhere else it prints SKIP.
- `panel/ember*_test.go`: frames at fixed sizes (they must fit the terminal), keys, overlays, the side panel, selection.
  The panel never sends desktop notifications from a test binary.
- A live change: `caminus ember agent install` then `caminus ember agent update NAME` installs this checkout's runtime
  into a running resident between goals (`--now` at the next step); its heartbeat names the runtime it runs.

## The lab

`tools/emberlab/` develops and tests Ember the way a model meets it: a real resident in a fresh home per run, a real
brain or a stand-in, and a scorer that does not trust the agent. It measures a harness change, and it lets you work
inside the harness with an agent while you design it.

| Module | |
|---|---|
| `lab.py` | the command line: `run`, `report`, `compare`, `propose`; `open`, `say`, `turn`, `reply`, `events`, `status`, `close` |
| `runner.py` | suites, arms, the run matrix, one run (fresh home, `once`, events, the check) |
| `brains.py` | `scripted:NAME`, `driven` (you answer each model call; `driven:caminus` plays a `caminus serve` whose answers carry `reply --timings`), `openai:URL[#MODEL]`, `openai+relay:URL#MODEL`, `anthropic:PORT#MODEL` |
| `hosts.py` | `local` (scratch folders as you) and `agent` (the agent account over Ember's SSH, under `~/lab/`) |
| `report.py` | tables per brain, arm and task; the A/B verdict |
| `proposal.py` | `propose`: a `proposed` SIM record becomes two arms, and the runs close it with `sim.observe` |
| `sessions.py` | long-lived lab agents to talk with or drive |
| `tui.py` | a terminal program in a hidden tmux window: keys in, exact screens out (text, colour, SVG) |

The suites live in `benchmarks/ember/suites/` ([their format](../../benchmarks/ember/README.md)).

**Measure a harness change.** An arm is a version of the harness: a checkout plus config.json keys and environment
variables. Run both arms on the same suite and brains, then compare:

```sh
python -I tools/emberlab/lab.py run --suite basic --brain openai:http://127.0.0.1:8093/v1 \
  --arm base=../caminus-testing --arm candidate=. --repeats 3 --out DIR
python -I tools/emberlab/lab.py compare DIR --base base --arm candidate
```

- **The score.** The task's check decides each run. The resident's own verdict is recorded beside it, and a goal that
  finished while its check failed counts as a false completion.
- **The verdict.** An arm is better only if it is better across the board: no brain's pass rate drops, no brain's
  false completions rise, and at least one improves. Fewer than three repeats per cell are marked noise-prone.
- **Order.** Arms alternate their order every repeat, so neither always runs first.
- **Records.** Each record names its runtime's commit and whether its tree was dirty.
- **Resuming.** `run` appends to `results.jsonl` and skips the ids already there, so an interrupted matrix resumes.

**Measure a proposal.** The post-goal reflection writes what would have helped as a `proposed` SIM record. `propose`
turns one into an experiment and closes it with what the runs showed:

```sh
python -I tools/emberlab/lab.py propose --sim-home HOME --record ID \
  --suite basic --brain anthropic:PORT#MODEL --config '{"sim": false}' --repeats 3 --out DIR
```

- **Two arms, one difference.** `base` runs the tree as it runs now and `arm` runs it with the proposal applied
  (`--config` / `--env`, or `--arm-checkout` for a code change). Two identical arms are refused: nothing differs.
- **The plan comes first.** Suite, arms, brains, the number of runs and every brain billed through the relay are
  printed before anything starts. A paid brain needs `--approve-paid`, a real model on the local host needs
  `--unsafe-local`, and `--dry-run` stops after the plan. A dry run touches nothing, including the network: an
  `openai:URL` brain with no `#MODEL` prints as `?@URL` and is asked for its model when the run starts (a real run
  resolves it before any identity is built).
- **The record carries the numbers.** `sim.observe` appends the verdict and each brain's pass rate, false
  completions and median steps, plus the suite and the tasks that ran; the observer is `emberlab`, and the
  predictor's brain stays named. The observation lands in the record's own goal, so `--goal` naming a different
  goal is refused before a run rather than accepted and ignored (a short id, a prefix of the record's goal, is
  accepted, as `say --goal` resolves one).
- **A closed record stays closed.** An `observed` record is not measured again; a `proposed` one is the input
  (`recorded` is refused: its change is already in the tree, so the A/B would measure nothing). A verdict of
  `incomplete` (a brain with no run of one arm) leaves the record open.
- **One folder, one experiment.** `--out` records the arms (checkout, commit, tree state, config, env) and the plan
  (suite, brains, `--only`, repeats, the approval flags granted as given), and a rerun that differs in any of them is
  refused: run ids carry no record id,
  so a shared folder would reuse the other experiment's rows. The checkouts are recorded as given, so an
  `--arm-checkout` under your home leaves that absolute path in `arms.json`: keep an `--out` folder private unless
  the paths in it are ones you would publish.
- **One race the plan does not close.** The record's status is re-read after `claim_folder`, which narrows but does
  not close the window: a resident can observe the record between that re-read and the last run. `write_observation`
  then catches `sim.observe`'s refusal of an observed version and exits with a plain message leaving the record as-is,
  so the cost is compute already spent, not a record the runs contradicted.
- **The exit code.** `propose` exits 0 when the verdict is `better across the board` or `no difference`, and 1 when
  it is `worse for ...` or another verdict (a script can gate on it); a run that errored, a refusal and a usage
  error exit non-zero and leave the record open.

**Work with the agent.** A lab session is a resident with its daemon running, in its own home:

```sh
python -I tools/emberlab/lab.py open s1 --brain openai:http://127.0.0.1:8093/v1 --fixture basic --out DIR
python -I tools/emberlab/lab.py say s1 "Try the tools in your work folder and tell me which ones got in your way" --out DIR
```

- **Ask it, or drive it.** Ask the agent what it can and cannot do from inside its account, have it try a tool, or
  steer a goal with `say --goal ID`.
- **Be the model.** With `--brain driven` you answer each model call yourself. `turn` prints the waiting request (the
  conversation tail, the tools offered, the newest result), and `reply --call TOOL --args JSON` or `reply --text`
  answers it. You see exactly what a model sees, gate refusals included.
- **The TUI.** `tui.py --session NAME --lab-out DIR` opens the chat on that session's home. It runs with its own
  config folders, so it never reads or writes your panel settings.
- **Close it.** A box (and the Chrome in it) outlives its daemon by design, so `close` stops more than the daemon. It
  also stops every job worker and command in the home's `jobs/*/state.json`, and the driven brain. It sends TERM, then
  KILL to whatever is still running 10 s later, and prints what it had to kill. It signals a pid only when that process
  names the session's folder, so a stale file can't reach anyone else's process.

**Hosts and safety.**

- **Real models run in the agent account.** A real model runs only on the `agent` host: the local host would give it a
  shell as you, and the lab refuses that unless you pass `--unsafe-local`.
- **What the agent host leaves alone.** It works under `~/lab/` in the agent account and never touches `~/homes` (the
  live sessions), a systemd unit or the owner's bridge. Each run has its own bridge, which nobody answers, so a root
  request times out to no.
- **Paid brains.** They go through the owner's key relay (`caminus ember relay`), whose daily cap is the spend guard.
  The lab never reads or passes a key.
- **Local servers.** A local server answers one request stream at a time (`--parallel 1`, the default for `openai:`).
  Don't point the lab at a server someone is using without asking: lab goals evict that server's cached prompt.
- **The output folder stays private.** It holds model output and paths from your machine, so keep it out of the
  repository.

**Real accounts.** `tui.py --cmd 'caminus ember ui' --read-only` drives your own chat with look-around keys only:
navigation, Escape, shift+tab, ^P, and Enter after a few read-only slash commands. A step that would send a goal,
start, stop or destroy a session is refused before the run begins.
