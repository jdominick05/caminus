// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

import (
	"strings"
	"testing"

	"github.com/charmbracelet/x/ansi"
)

func TestTheLatestThoughtsStayUp(t *testing.T) {
	old := g
	defer func() { g = old }()
	g = glyphTiers["unicode"]
	m := chatFixture(t)
	m.height = 44 // below about 22 body rows the idle box gives its rows to the transcript
	m.residentEvents = append(m.residentEvents,
		residentEvent{Seq: 600, Goal: "original", Kind: "assistant", Data: map[string]any{"reasoning": "first I check the CVE list"}},
		residentEvent{Seq: 601, Goal: "original", Kind: "assistant", Data: map[string]any{"reasoning": "then the kernel source for the missing return"}})
	idle := ansi.Strip(m.liveBlock(110))
	if strings.Contains(idle, "▀") || !strings.Contains(idle, "thoughts") || !strings.Contains(idle, "missing return") {
		t.Fatalf("idle, the latest thoughts stay up (no Ember beside them):\n%s", idle)
	}
	if strings.Index(idle, "first I check") > strings.Index(idle, "missing return") {
		t.Fatal("the thoughts run downward, newest last")
	}
	m.chat.live = residentLive{active: true, turn: "t", reasoning: "now drafting the report"}
	live := ansi.Strip(m.liveBlock(110))
	if !strings.Contains(live, "now drafting the report") || strings.Index(live, "missing return") > strings.Index(live, "now drafting") {
		t.Fatalf("live thoughts append below the past ones:\n%s", live)
	}
}

func TestEmbersBoxShowsTheThoughtChainWithoutReasoning(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 50
	m.residentEvents = append(m.residentEvents,
		residentEvent{Seq: 990, Goal: "original", Kind: "assistant", Data: map[string]any{
			"content": "Let me check the BL density first.",
			"tool_calls": []any{map[string]any{"id": "c1", "type": "function", "function": map[string]any{
				"name": "terminal", "arguments": `{"command":"python3 density.py xbl.img"}`}}, map[string]any{"id": "c2", "type": "function",
				"function": map[string]any{"name": "search", "arguments": `{"path":"src","pattern":"density\\("}`}}}}},
		residentEvent{Seq: 991, Goal: "original", Kind: "tool_result", Data: map[string]any{"name": "terminal", "result": map[string]any{"output": "0.0256"}}})
	box := ansi.Strip(m.liveBlock(90))
	if !strings.Contains(box, "Let me check the BL density first.") || !strings.Contains(box, "→ terminal  python3 density.py xbl.img") ||
		!strings.Contains(box, `→ search  density\(`) {
		t.Fatalf("without reasoning, the words and the tool calls are the chain:\n%s", box)
	}
	if strings.Contains(box, "no thoughts yet") {
		t.Fatal("the note shows only before any reply")
	}
	// a goal with no replies yet keeps the latest chain from any goal: the box never empties
	m.resident.Goals = append(m.resident.Goals, residentGoal{ID: "fresh", State: "working", Prompt: "new"})
	m.resident.Goals[0].State = "completed"
	if box := ansi.Strip(m.liveBlock(90)); !strings.Contains(box, "BL density") {
		t.Fatalf("a fresh goal keeps the latest chain:\n%s", box)
	}
}
