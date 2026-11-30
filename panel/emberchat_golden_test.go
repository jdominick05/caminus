// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
)

// goldenChat is a full chat screen with every part showing: the header (a goal long enough to expand), the
// transcript with a Markdown reply (a list and a code fence), tool cards, the thought box, the side pane on a wide
// terminal, a draft in the compose box and the status line. Its times are fixed, relative to now, so a frame does not
// depend on the clock.
func goldenChat(t *testing.T, w, h int) emberModel {
	t.Helper()
	t.Setenv("XDG_STATE_HOME", t.TempDir())
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("HOME", t.TempDir())
	m := emberModel{agentName: "resident", tab: 6, width: w, height: h, mode: "normal", sshOK: true}
	m.initChat()
	const goal = "g1"
	prompt := "The stock total in inventory.py is too low. Find out why, fix it, and run the tests. Keep the change " +
		"small: one line if it can be one, and say in the summary which row was dropped and why the tests did not " +
		"catch it before. Then check the other totals in the same file for the same slice, and list them. If one of " +
		"them has it too, fix it the same way, add a test that has a non-zero first row for each, run the whole suite " +
		"again, and say what each of the changed totals reads now against what it read before the change, so the " +
		"owner can check them by hand against the stock sheet for this month."
	call := func(id, name string, args map[string]any) map[string]any {
		raw, _ := json.Marshal(args)
		return map[string]any{"id": id, "type": "function", "function": map[string]any{"name": name, "arguments": string(raw)}}
	}
	turn := func(text, reasoning string, calls ...map[string]any) map[string]any {
		d := map[string]any{"role": "assistant", "content": text, "reasoning": reasoning}
		if len(calls) > 0 {
			l := make([]any, len(calls))
			for i, c := range calls {
				l[i] = c
			}
			d["tool_calls"] = l
		}
		return d
	}
	res := func(id, name string, r map[string]any) map[string]any {
		return map[string]any{"name": name, "call_id": id, "result": r}
	}
	todo := func(states ...string) map[string]any {
		texts := []string{"read inventory.py", "state the done check", "fix total_value", "run the tests"}
		items := make([]any, len(texts))
		for i, s := range texts {
			items[i] = map[string]any{"text": s, "state": states[i]}
		}
		return map[string]any{"items": items}
	}
	src := "    14\tdef total_value(items):\n    15\t    total = 0.0\n    16\t    for name, qty, price in items[1:]:\n" +
		"    17\t        total += qty * price\n    18\t    return round(total, 2)\n"
	reply := "The first row never counted:\n\n- `total_value` started at `items[1:]`\n- the tests only checked a " +
		"list whose first row was zero\n\n```python\nfor name, qty, price in items:\n    total += qty * price\n```\n"
	events := []map[string]any{
		{"kind": "goal_queued", "data": map[string]any{"prompt": prompt}},
		{"kind": "todo", "data": todo("in_progress", "pending", "pending", "pending")},
		{"kind": "assistant", "data": turn("", "Start where the total is computed.", call("c1", "read", map[string]any{"path": "inventory.py"}))},
		{"kind": "tool_result", "data": res("c1", "read", map[string]any{"path": "inventory.py", "lines": 25.0, "shown": "14-18", "text": src})},
		{"kind": "assistant", "data": turn("", "The slice drops row one.", call("c4", "edit", map[string]any{"path": "inventory.py", "old": "items[1:]:", "new": "items:"}))},
		{"kind": "tool_result", "data": res("c4", "edit", map[string]any{"path": "inventory.py", "replaced": 1.0, "added": 1.0, "removed": 1.0,
			"diff": "@@ -16,1 +16,1 @@\n-    for name, qty, price in items[1:]:\n+    for name, qty, price in items:"})},
		{"kind": "todo", "data": todo("done", "done", "done", "in_progress")},
		{"kind": "assistant", "data": turn(reply, "")},
	}
	now := float64(time.Now().Unix())
	var evs []residentEvent
	for i, e := range events {
		evs = append(evs, residentEvent{Seq: i + 1, Ts: now - 3600 + float64(i*15), Goal: goal, Kind: e["kind"].(string), Data: e["data"].(map[string]any)})
	}
	hit := 0.91
	st := residentStatus{Name: "resident", Model: "swift-1.5", Context: 32768, ContextUsed: 9400, DaemonAlive: true,
		TokPerS: 42.3, PromptTokPerS: 771, SpeedSource: "engine", OnlineS: 5400, CacheHit: &hit,
		Compactions: map[string]int{goal: 0}, LastEvent: len(evs),
		Goals: []residentGoal{{ID: goal, Prompt: prompt, State: "working", Steps: 3}}}
	m.receiveResident(residentMsg{agent: "resident", status: st, events: evs})
	m.chat.live.active, m.chat.live.tools = true, []string{"terminal"}
	m.chat.live.reasoning = "The slice dropped the first row; with it back the total should be 93.11. Running the tests again to check."
	m.chat.compose.SetValue("Good. Now check total_cost for the same slice.")
	m.chat.transcript.GotoBottom()
	return m
}

// TestChatGoldenFrames: the whole chat screen at 80 x 24 and 160 x 40, its header collapsed and expanded, byte for
// byte (LLMTOP_GOLDEN=update after a deliberate change). It holds the screen still while the chat's code moves.
func TestChatGoldenFrames(t *testing.T) {
	old, oldG, oldLocal := version, g, time.Local
	version, g, time.Local = "0.1.0", glyphTiers["unicode"], time.UTC
	defer func() { version, g, time.Local = old, oldG, oldLocal }()
	for _, c := range []struct {
		name string
		w, h int
		head bool
	}{{"chat_80x24.txt", 80, 24, false}, {"chat_80x24_head.txt", 80, 24, true},
		{"chat_80x40.txt", 80, 40, false}, {"chat_160x40.txt", 160, 40, false}, {"chat_160x40_head.txt", 160, 40, true}} {
		m := goldenChat(t, c.w, c.h)
		if c.head {
			if !m.headExpandable(c.w) {
				t.Fatalf("%s: the goal does not expand", c.name)
			}
			next, _ := m.toggleHead()
			m = next.(emberModel)
		}
		got := ansi.Strip(m.renderChat()) + "\n"
		for i, l := range strings.Split(got, "\n") {
			if lipgloss.Width(l) > c.w {
				t.Fatalf("%s line %d: %d cells", c.name, i+1, lipgloss.Width(l))
			}
		}
		p := filepath.Join("testdata", c.name)
		if os.Getenv("LLMTOP_GOLDEN") == "update" {
			if err := os.WriteFile(p, []byte(got), 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		want, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("%s: %v (LLMTOP_GOLDEN=update writes it)", c.name, err)
		}
		if got != string(want) {
			t.Errorf("%s differs (LLMTOP_GOLDEN=update after a deliberate change):\n%s", c.name, got)
		}
	}
}
