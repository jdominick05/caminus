// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

import (
	"bufio"
	"fmt"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	tea "charm.land/bubbletea/v2"
	"charm.land/glamour/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
	"io/fs"
)

// chatFixture isolates the panel's user-state writes (last-session file) in a
// temporary state dir; a test or benchmark must never touch the human's state.
func chatFixture(tb testing.TB) emberModel {
	tb.Helper()
	tb.Setenv("XDG_STATE_HOME", tb.TempDir())
	m := emberModel{agentName: "resident", tab: 6, width: 90, height: 28, mode: "normal"}
	m.initChat()
	m.chat.cards = true // the card tests predate the compact view; TestCompactTranscript covers it
	m.receiveResident(residentMsg{agent: "resident", status: residentStatus{Name: "resident", Model: "local-model", Context: 1048574, DaemonAlive: true, LastEvent: 1, Goals: []residentGoal{{ID: "original", State: "working", Prompt: "a goal"}}}, events: []residentEvent{{Seq: 1, Goal: "original", Kind: "goal_queued", Data: map[string]any{"prompt": "a goal"}}}})
	return m
}

func TestChatRetainsTranscriptAndScrollAnchorOnRefresh(t *testing.T) {
	m := chatFixture(t)
	for i := 2; i < 32; i++ {
		m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{{Seq: i, Goal: "original", Kind: "assistant", Data: map[string]any{"content": fmt.Sprintf("Observation %d stays in the transcript.", i)}}}})
	}
	m.chat.transcript.GotoTop()
	before := ansi.Strip(m.chat.transcript.View())
	m.chat.compose.SetValue("a draft survives")
	m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{{Seq: 32, Goal: "original", Kind: "assistant", Data: map[string]any{"content": "new activity"}}}})
	if m.chat.transcript.YOffset() != 0 || ansi.Strip(m.chat.transcript.View()) != before {
		t.Fatal("new activity moved the reader")
	}
	plain := ansi.Strip(m.chat.content)
	if !strings.Contains(plain, "Observation 2 stays") || !strings.Contains(plain, "new activity") {
		t.Fatal("old or new transcript disappeared")
	}
	if m.chat.compose.Value() != "a draft survives" {
		t.Fatal("poll replaced input")
	}
	m.chat.transcript.GotoBottom()
	m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{{Seq: 33, Goal: "original", Kind: "assistant", Data: map[string]any{"content": "latest activity"}}}})
	if !m.chat.transcript.AtBottom() || !strings.Contains(ansi.Strip(m.chat.transcript.View()), "latest activity") {
		t.Fatal("following the live tail failed")
	}
}

// (#358) A paused goal earlier in the list must not shadow the one that is working: the header, the task list
// and the composer followed the paused goal while the transcript streamed the working one.
func TestTheHeaderAndTasksFollowTheWorkingGoalNotAPausedOne(t *testing.T) {
	m := chatFixture(t)
	m.resident.DaemonAlive = true
	m.resident.Goals = []residentGoal{
		{ID: "041c4309aa", State: "paused", Prompt: "the weekly SIM backlog", Steps: 41},
		{ID: "e0990951bb", State: "working", Prompt: "fix the ember bugs", Steps: 7},
	}
	m.goalSel, m.chat.target = 0, "041c4309aa" // as a refresh left it: the paused goal shown
	m.residentEvents = []residentEvent{
		{Seq: 5, Goal: "e0990951bb", Kind: "todo", Data: map[string]any{"items": []any{
			map[string]any{"text": "open the PR", "state": "in_progress"},
		}}},
	}
	m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{
		{Seq: 6, Goal: "e0990951bb", Kind: "assistant", Data: map[string]any{"content": "pushing the branch"}},
	}})
	if g := m.selectedResidentGoal(); g == nil || g.ID != "e0990951bb" {
		t.Fatalf("the selection followed %v, want the working goal", g)
	}
	if m.chat.target != "e0990951bb" {
		t.Fatalf("the composer targets %q, want the working goal", m.chat.target)
	}
	h := ansi.Strip(m.chatHead(140))
	if !strings.Contains(h, "fix the ember bugs") || strings.Contains(h, "weekly SIM backlog") {
		t.Fatalf("the header speaks about the working goal:\n%s", h)
	}
	if strings.Contains(h, "paused") {
		t.Fatalf("the header shows the paused goal's state:\n%s", h)
	}
	if p := ansi.Strip(m.sidePanel(40, 8)); !strings.Contains(p, "open the PR") {
		t.Fatalf("the tasks are the working goal's:\n%s", p)
	}
	if title := m.composerTitle(); title != "to goal e0990951" {
		t.Fatalf("the composer says %q, want the working goal", title)
	}
}

// (#358) A goal picked by hand in the overlay stays shown, and the header says it is not the running one, so
// "paused" never reads as what the agent is doing.
func TestTheHeaderMarksAGoalPickedByHandAsNotTheRunningOne(t *testing.T) {
	m := chatFixture(t)
	m.resident.DaemonAlive = true
	m.resident.Goals = []residentGoal{
		{ID: "041c4309aa", State: "paused", Prompt: "the weekly SIM backlog", Steps: 41},
		{ID: "e0990951bb", State: "working", Prompt: "fix the ember bugs", Steps: 7},
	}
	m.chat.pickedGoal = "041c4309aa" // chosen in the Goals overlay: a refresh does not move off it
	m.goalSel = 0
	m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{
		{Seq: 6, Goal: "e0990951bb", Kind: "assistant", Data: map[string]any{"content": "pushing the branch"}},
	}})
	if g := m.selectedResidentGoal(); g == nil || g.ID != "041c4309aa" {
		t.Fatalf("a goal picked by hand moved to %v", g)
	}
	h := ansi.Strip(m.chatHead(140))
	if !strings.Contains(h, "viewing paused") || !strings.Contains(h, "e0990951 working") {
		t.Fatalf("the header marks the picked goal as not the running one:\n%s", h)
	}
}

// (#358) A stopped daemon runs nothing: its goals' last states are stale, so a refresh must not follow a goal
// whose state still says "working" over the one the owner is reading.
func TestAStoppedDaemonDoesNotFollowAStaleWorkingGoal(t *testing.T) {
	m := chatFixture(t)
	m.resident.DaemonAlive = false
	m.resident.Goals = []residentGoal{
		{ID: "041c4309aa", State: "paused", Prompt: "the weekly SIM backlog", Steps: 41},
		{ID: "e0990951bb", State: "working", Prompt: "fix the ember bugs", Steps: 7},
	}
	m.goalSel, m.chat.target = 0, "041c4309aa"
	m.receiveResident(residentMsg{agent: "resident", status: m.resident})
	if g := m.selectedResidentGoal(); g == nil || g.ID != "041c4309aa" {
		t.Fatalf("a stopped daemon moved the shown goal to %v", g)
	}
	if m.chat.target != "041c4309aa" {
		t.Fatalf("a stopped daemon retargeted the composer to %q", m.chat.target)
	}
}

func TestChatComposerCapturesTargetAndKeepsFailedDraft(t *testing.T) {
	m := chatFixture(t)
	m.chat.compose.SetValue("Use existing tools.\nKeep café and 漢字 intact.")
	m.receiveResident(residentMsg{agent: "resident", status: residentStatus{LastEvent: 2, Goals: []residentGoal{{ID: "other", State: "working"}, {ID: "original", State: "working"}}}})
	if m.chat.target != "original" {
		t.Fatal("poll redirected steering")
	}
	next, _ := m.finishCompose(residentComposeResult{agent: "resident", err: "connection failed"})
	m = next.(emberModel)
	if !strings.Contains(m.chat.compose.Value(), "café") {
		t.Fatal("failed delivery lost Unicode draft")
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	m = next.(emberModel)
	if !m.chat.compose.Focused() || m.chat.compose.Value() == "" {
		t.Fatal("Esc while idle does nothing: the draft and the composer stay")
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	m = next.(emberModel)
	if !m.chat.compose.Focused() {
		t.Fatal("Enter should resume editing")
	}
}

func TestChatSlashCommandsAndNewGoalRemainExplicit(t *testing.T) {
	m := chatFixture(t)
	m.chat.compose.SetValue("/new")
	next, cmd := m.submitCompose()
	m = next.(emberModel)
	if cmd != nil || !m.chat.newGoal {
		t.Fatal("/new should prepare input, not submit")
	}
	m.receiveResident(residentMsg{agent: "resident", status: m.resident})
	if !m.chat.newGoal || m.chat.target != "" {
		t.Fatal("poll changed an explicit new goal into steering")
	}
	m.chat.compose.SetValue("/unknown keep this")
	next, cmd = m.submitCompose()
	m = next.(emberModel)
	if cmd != nil || m.chat.compose.Value() != "/unknown keep this" {
		t.Fatal("unknown slash command was sent or lost")
	}
}

func TestChatPasteAndFrameStayWithinTerminal(t *testing.T) {
	for _, size := range [][2]int{{40, 18}, {80, 24}, {140, 40}} {
		m := chatFixture(t)
		m.width, m.height = size[0], size[1]
		text := "a Unicode café draft\nsecond line\nthird line\nfourth line"
		next, _ := m.Update(tea.PasteMsg{Content: text})
		m = next.(emberModel)
		if m.chat.compose.Value() != text {
			t.Fatalf("paste changed: %q", m.chat.compose.Value())
		}
		frame := m.render()
		rows := strings.Split(frame, "\n")
		if len(rows) > size[1] {
			t.Fatalf("%v: %d lines overflow terminal", size, len(rows))
		}
		for _, line := range rows {
			if ansi.StringWidth(line) > size[0] {
				t.Fatalf("%v: line too wide: %q", size, ansi.Strip(line))
			}
		}
		if !strings.Contains(ansi.Strip(frame), "to goal original") {
			t.Fatal("bottom composer missing its target")
		}
	}
}

// The composer is the shell's: the target rides on its top border (the old label line, moved), one prompt mark sits on
// the first line only, the hint says what Enter does now, and the frame still fits the terminal at both extremes.
func TestComposerCarriesItsTargetOnTheBorder(t *testing.T) {
	for _, size := range [][2]int{{40, 16}, {100, 30}} {
		m := chatFixture(t) // the selected goal "original" is working
		m.width, m.height = size[0], size[1]
		m.syncChat()
		frame := ansi.Strip(m.render())
		if !strings.Contains(frame, "─ to goal original ─") {
			t.Fatalf("%v: the composer's border does not name its goal:\n%s", size, frame)
		}
		box := ansi.Strip(m.chatComposer())
		if n := strings.Count(box, g.user); n != 1 {
			t.Fatalf("%v: the composer drew %d prompt marks, want one:\n%s", size, n, box)
		}
		if !strings.Contains(box, "message the agent") || !strings.Contains(box, "Enter nudges") || !strings.Contains(box, "/steer") {
			t.Fatalf("%v: the hint does not say what Enter does:\n%s", size, box)
		}
		m.chat.compose.SetValue("first line\nsecond line")
		box = ansi.Strip(m.chatComposer())
		if n := strings.Count(box, g.user); n != 1 {
			t.Fatalf("%v: a multi-line draft drew %d prompt marks:\n%s", size, n, box)
		}
		if !strings.Contains(box, "  second line") {
			t.Fatalf("%v: the continuation line lost its indent:\n%s", size, box)
		}
		m.chat.newGoal, m.chat.target = true, ""
		m.chat.compose.Reset()
		m.syncChat()
		box = ansi.Strip(m.chatComposer())
		if !strings.Contains(box, "─ new goal ─") || !strings.Contains(box, "type a goal") || !strings.Contains(box, "Enter starts it") {
			t.Fatalf("%v: a new goal does not say what Enter does:\n%s", size, box)
		}
		frame = ansi.Strip(m.render())
		rows := strings.Split(frame, "\n")
		if len(rows) > size[1] {
			t.Fatalf("%v: %d rows overflow the terminal", size, len(rows))
		}
		for _, line := range rows {
			if ansi.StringWidth(line) > size[0] {
				t.Fatalf("%v: line too wide: %q", size, line)
			}
		}
	}
}

func TestChatDisplaysCommandArgumentsAndEscapesControls(t *testing.T) {
	m := chatFixture(t)
	e := residentEvent{Kind: "assistant", Data: map[string]any{"tool_calls": []any{map[string]any{"function": map[string]any{"name": "terminal", "arguments": "{\"command\":\"printf hello #\\u001b[2K\\rhidden\"}"}}}}}
	block := m.chat.eventBlock(e)
	plain := ansi.Strip(block)
	for _, want := range []string{g.tool + " terminal", "printf", `\x1b`, "hidden"} {
		if !strings.Contains(plain, want) {
			t.Fatalf("missing %q in %q", want, plain)
		}
	}
	if strings.Contains(plain, "\x1b") || strings.Contains(plain, "\r") {
		t.Fatal("untrusted terminal controls survived rendering")
	}
	if !strings.Contains(block, "\x1b[") {
		t.Fatal("markdown/code rendering produced no highlighting")
	}
}

func TestChatLoadsHistoryAcrossMoreThanOnePageAndRejectsOldAgent(t *testing.T) {
	dir := t.TempDir()
	cli := filepath.Join(dir, "fake-cli")
	script := "#!/usr/bin/env python3\nimport sys,json\nif sys.argv[3]=='status': print(json.dumps(dict(name='resident',last_event=1201,goals=[])))\nelse:\n after=int(sys.argv[6]); print(json.dumps([dict(seq=i,goal='g',kind='assistant',data=dict(content=str(i))) for i in range(after+1,min(1202,after+201))]))\n"
	if err := os.WriteFile(cli, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	m := emberModel{cli: []string{cli}, agentName: "resident", width: 80, height: 24}
	m.initChat()
	// a fresh open: the newest maxResidentEvents/2 in one refresh, not the whole history from event 1
	m.receiveResident(residentRefresh(m)().(residentMsg))
	if m.chat.seq != 1201 || len(m.residentEvents) != maxResidentEvents/2 || m.residentEvents[0].Seq != 1201-maxResidentEvents/2+1 {
		t.Fatalf("fresh open: cursor=%d count=%d first=%d", m.chat.seq, len(m.residentEvents), m.residentEvents[0].Seq)
	}
	// a session behind its resident (it was open, the agent ran on) catches up 800 a refresh, nothing skipped
	b := emberModel{cli: []string{cli}, agentName: "resident", width: 80, height: 24}
	b.initChat()
	b.chat.seq = 1
	b.receiveResident(residentRefresh(b)().(residentMsg))
	if b.chat.seq != 801 {
		t.Fatalf("bounded catch-up cursor=%d", b.chat.seq)
	}
	b.receiveResident(residentRefresh(b)().(residentMsg))
	if b.chat.seq != 1201 || len(b.residentEvents) != 1200 {
		t.Fatalf("history missing: cursor=%d count=%d", b.chat.seq, len(b.residentEvents))
	}
	next, _ := m.Update(residentMsg{agent: "another", status: residentStatus{LastEvent: 9000}})
	if next.(emberModel).resident.LastEvent != 1201 {
		t.Fatal("old session reply contaminated current session")
	}
}

func TestSessionHomeOpensChatAndKeepsFiveMainPages(t *testing.T) {
	t.Setenv("XDG_STATE_HOME", t.TempDir())
	m := emberModel{agentName: "resident", tab: 7, sessionNames: []string{"resident", "research"}, sessionSel: 1, width: 90, height: 28}
	next, _ := m.sessionKeys("enter")
	m = next.(emberModel)
	if m.tab != 6 || m.agentName != "research" || !m.chat.compose.Focused() {
		t.Fatal("session did not open into composer")
	}
	if len(emberNavigation) != 5 || nextEnvTab(7, 1) != 5 || nextEnvTab(6, 1) != 7 {
		t.Fatal("navigation should start at sessions with five pages")
	}
}

func TestChatRejectsResponsesFromAnEarlierVisitToTheSameSession(t *testing.T) {
	m := chatFixture(t)
	m.openResident("other")
	m.openResident("resident")
	next, _ := m.Update(residentMsg{agent: "resident", epoch: 0, status: residentStatus{LastEvent: 900}, events: []residentEvent{{Seq: 900}}})
	m = next.(emberModel)
	if m.chat.seq != 0 || len(m.residentEvents) != 0 {
		t.Fatal("old visit skipped initial history pages")
	}
	m.chat.target, m.chat.selectID, m.chat.newGoal = "new-id", "new-id", false
	m.receiveResident(residentMsg{agent: "resident", epoch: m.residentEpoch, status: residentStatus{Goals: []residentGoal{{ID: "old", State: "completed"}}}})
	if m.chat.target != "new-id" || m.chat.newGoal {
		t.Fatal("stale status redirected a just-submitted goal")
	}
}

func TestMemoryOpensInTheScrollingViewer(t *testing.T) {
	// /memory reads the file into the viewer /diff uses: it fits the terminal and Page Down scrolls it.
	m := chatFixture(t)
	m.width, m.height = 80, 24
	if _, cmd := m.chatSlash("/memory"); cmd == nil {
		t.Fatal("/memory reads the memory file")
	}
	var long []string
	for i := 0; i < 90; i++ {
		long = append(long, fmt.Sprintf("memory line %d with a long but readable note", i))
	}
	next, _ := m.Update(textViewMsg{title: "memory · resident", lines: long})
	m = next.(emberModel)
	frame := m.render()
	if !m.chat.view.open || !strings.Contains(ansi.Strip(frame), "memory line 0") {
		t.Fatalf("the memory shows in the viewer:\n%s", ansi.Strip(frame))
	}
	if len(strings.Split(frame, "\n")) > m.height {
		t.Fatal("the viewer exceeded terminal height")
	}
	for _, line := range strings.Split(frame, "\n") {
		if ansi.StringWidth(line) > m.width {
			t.Fatal("the viewer exceeded terminal width")
		}
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyPgDown})
	m = next.(emberModel)
	if m.chat.view.top == 0 {
		t.Fatal("Page Down scrolls the viewer")
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	if next.(emberModel).chat.view.open {
		t.Fatal("Esc closes the viewer")
	}
}

func TestThePlanOpensWholeAndGoalsPauseWithP(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 40
	var plan []string
	for i := 0; i < 30; i++ {
		plan = append(plan, fmt.Sprintf("%d. step number %d", i+1, i+1))
	}
	m.resident.Goals = append(m.resident.Goals, residentGoal{ID: "p1abcdef", State: "waiting_plan", PlanText: strings.Join(plan, "\n")})
	next, _ := m.chatSlash("/plan")
	m = next.(emberModel)
	if !m.chat.view.open || !strings.Contains(strings.Join(m.chat.view.lines, "\n"), "30. step number 30") || !strings.Contains(m.chat.view.keys, "/plan approve") {
		t.Fatalf("/plan alone opens the whole waiting plan: %+v", m.chat.view)
	}
	if s := actionSentence([]string{"pause", "resident", "p1abcdef", "--json"}, []byte(`{"id":"p1abcdef"}`)); !strings.Contains(s, "pauses") || strings.Contains(s, "{") {
		t.Fatalf("a control answers in words: %q", s)
	}
	if s := actionSentence([]string{"send", "resident", "--goal-id", "g", "--steer"}, []byte(`{"queued":true,"resume_required":true}`)); !strings.Contains(s, "/resume") {
		t.Fatalf("a steer on a stopped goal says it waits for /resume: %q", s)
	}
	if s := actionSentence([]string{"memory", "resident", "--stdin", "--json"}, []byte(`{"memory":"# a long file"}`)); s != "remembered" {
		t.Fatalf("/remember says remembered, not the file: %q", s)
	}
}

func TestHistoryWrapPreservesLongUnicodeOutputAndReflowsOnResize(t *testing.T) {
	m := chatFixture(t)
	text := "start_" + strings.Repeat("A", 160) + strings.Repeat("界🙂", 40) + "_end"
	m.chat.expanded = true // output is folded by default; an open card must keep every character
	m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{{Seq: 2, Goal: "original", Kind: "tool_result", Data: map[string]any{"name": "terminal", "result": map[string]any{"output": text}}}}})
	for _, width := range []int{90, 40, 120} {
		m.width = width
		m.syncChat()
		plain := ansi.Strip(m.chat.content)
		if !utf8.ValidString(plain) {
			t.Fatal("wrapping split a UTF-8 character")
		}
		// The card rule sits at the start of every wrapped line, so drop it before asking whether the
		// unbroken run survived: the invariant is that no character is lost or split, not that the gutter
		// is invisible.
		if !strings.Contains(strings.ReplaceAll(strings.Join(strings.Fields(plain), ""), "│", ""), text) {
			t.Fatal("long output disappeared during wrapping/resize")
		}
		for _, line := range strings.Split(m.chat.content, "\n") {
			if ansi.StringWidth(line) > width {
				t.Fatalf("history line exceeds %d cells", width)
			}
		}
		m.chat.compose.SetValue("draft")
		before := m.chat.content
		next, _ := m.Update(tea.KeyPressMsg{Code: 'x', Text: "x"})
		m = next.(emberModel)
		_ = m.View()
		if m.chat.content != before || m.chat.compose.Value() != "draftx" {
			t.Fatal("typing replaced history or lost input")
		}
	}
}

func sortedCopy(in []string) []string {
	out := append([]string(nil), in...)
	sort.Strings(out)
	return out
}

func TestSlashAutocompleteMatchesAndTabCycles(t *testing.T) {
	if got := slashMatches("/se"); fmt.Sprint(sortedCopy(got)) != "[/sessions]" {
		t.Fatalf("unexpected matches: %v", got)
	}
	if got := slashMatches("/si"); fmt.Sprint(sortedCopy(got)) != "[/sim]" {
		t.Fatalf("unexpected matches: %v", got)
	}
	if got := slashMatches("/st"); fmt.Sprint(sortedCopy(got)) != "[/start /steer /studio]" {
		t.Fatalf("unexpected matches: %v", got)
	}
	if got := slashMatches("/s"); fmt.Sprint(sortedCopy(got)) != "[/sessions /sim /start /steer /studio]" {
		t.Fatalf("unexpected matches: %v", got)
	}
	for _, draft := range []string{"", "hello", "/remember queue pace", "/new\nsome goal"} {
		if got := slashMatches(draft); got != nil {
			t.Fatalf("unexpected matches for %q: %v", draft, got)
		}
	}
	for _, c := range slashCommands {
		if !strings.Contains("/help /quit /new /approvals /sessions /remember /sim /goals /start /cancel /compact /resume /theme /deny /steer /memory /context /model /advisor /effort /pause /halt /studio /btw /diff /rewind /plan /panel /", c.name+" ") {
			t.Fatalf("autocomplete offers %q, which chatSlash does not handle", c.name)
		}
	}
	m := chatFixture(t)
	m.chat.compose.SetValue("/s")
	next, done := m.cycleSlash()
	m = next.(emberModel)
	// (A to Z, as the menu lists them)
	if !done || m.chat.compose.Value() != "/sessions " {
		t.Fatalf("first Tab gave %q", m.chat.compose.Value())
	}
	next, done = m.cycleSlash()
	m = next.(emberModel)
	if !done || m.chat.compose.Value() != "/sim " {
		t.Fatalf("second Tab gave %q", m.chat.compose.Value())
	}
	next, done = m.cycleSlash()
	m = next.(emberModel)
	if !done || m.chat.compose.Value() != "/start " {
		t.Fatalf("third Tab gave %q", m.chat.compose.Value())
	}
	next, done = m.cycleSlash()
	m = next.(emberModel)
	if !done || m.chat.compose.Value() != "/steer " {
		t.Fatalf("fourth Tab gave %q", m.chat.compose.Value())
	}
	m.chat.compose.SetValue("/new steer me")
	next, done = m.cycleSlash()
	if done {
		t.Fatal("Tab completed an argument draft")
	}
	if m.chat.compose.Value() != "/new steer me" {
		t.Fatal("cycle changed the draft")
	}
}

func TestSessionSwitcherShowsCardsAndSwitches(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 120, 40
	m.sessionNames = []string{"research", "resident"}
	m.sessionCards = []sessionCard{
		{name: "research", status: "working", goal: "survey the harness papers", model: "claude-haiku-5-5", github: "ember-bot",
			workingS: 720, spendGoal: 0.42, spendToday: 4.12, speed: replySpeed{write: 61}, ctxUsed: 52000, ctx: 1000000},
		{name: "resident", status: "listening", goal: "review the design", model: "swift-1.5"}}
	m.chat.compose.SetValue("an unsent draft")
	next, _ := m.chatKey(tea.KeyPressMsg{Code: 'p', Mod: tea.ModCtrl})
	m = next.(emberModel)
	if !m.chat.picker || m.chat.compose.Value() != "an unsent draft" {
		t.Fatal("Ctrl+P opens the switcher and keeps the draft")
	}
	frame := ansi.Strip(m.render())
	for _, want := range []string{"research", "● working", "survey the harness papers", "working 12m", "$0.42 on this goal",
		"$4.12 today in this session", "claude-haiku-5-5 · ~61 tok/s est. · 52K/1M", "GitHub ember-bot", "resident", "○ listening",
		"no GitHub account", "worked ", "+ new session"} {
		if !strings.Contains(frame, want) {
			t.Fatalf("a card shows %q:\n%s", want, frame)
		}
	}
	for _, row := range strings.Split(frame, "\n") {
		if ansi.StringWidth(row) > m.width {
			t.Fatalf("a row passes the terminal: %q", row)
		}
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyRight})
	m = next.(emberModel)
	if m.chat.pickerSel != 1 {
		t.Fatal("→ moves to the next card")
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	m = next.(emberModel)
	if m.chat.picker || !m.chat.compose.Focused() || m.chat.compose.Value() != "an unsent draft" {
		t.Fatal("Esc goes back to the chat with the draft")
	}
	// Shift+Tab opens it when nothing is being completed
	m.chat.compose.SetValue("")
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyTab, Mod: tea.ModShift})
	m = next.(emberModel)
	if !m.chat.picker {
		t.Fatal("Shift+Tab opens the switcher")
	}
	// a click on the first card switches to it
	box := m.pickerBox()
	top := m.height - lipgloss.Height(m.chatFoot(m.width)) - lipgloss.Height(box)
	if m.cardAt(3, top+3) != 0 || m.cardAt(cardW+4, top+3) != 1 {
		t.Fatalf("a click maps to the card under it (top %d)", top)
	}
	next, _ = m.chatUpdate(tea.MouseClickMsg{X: 3, Y: top + 3, Button: tea.MouseLeft})
	m = next.(emberModel)
	if m.agentName == "research" {
		t.Fatal("the press only arms: a drag from a card selects its text instead of switching")
	}
	next, _ = m.chatUpdate(tea.MouseReleaseMsg{X: 3, Y: top + 3, Button: tea.MouseLeft})
	m = next.(emberModel)
	if m.agentName != "research" || m.chat.picker {
		t.Fatalf("a click on a card switches to its session: %q", m.agentName)
	}
}

// A card with children is taller than the base seven lines (the workers row plus up to three child lines), so the
// switcher must measure each row it draws. A fixed seven counted a tall card as short: the box grew past the bottom
// of the screen, and a click on the tall card's lower lines mapped to the row below it (#384 review).
func TestSwitcherClickMapsPastASevenLineCardWithChildren(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 120, 40
	m.sessionNames = []string{"tall", "flat", "third", "fourth"}
	m.sessionCards = []sessionCard{
		{name: "tall", status: "listening", goal: "a session with children that spends money",
			workers: []residentWorker{{Child: "c1", Permissions: "read-only", Goal: "read the notes", Outcome: "completed"}}},
		{name: "flat", status: "listening"},
		{name: "third", status: "listening"},
		{name: "fourth", status: "listening"},
	}
	m.chat.picker = true
	cols, cw := cardCols(118), cardWidth(118)
	if cols != 2 {
		t.Fatalf("two cards a row at width 120, got %d", cols)
	}
	if h := len(m.sessionCardView(m.sessionCards[0], false, cw)); h != 9 {
		t.Fatalf("a card with one child is nine lines, got %d", h)
	}
	top := m.height - lipgloss.Height(m.chatFoot(m.width)) - lipgloss.Height(m.pickerBox())
	// The tall card fills its row's nine lines: a click anywhere on it, including below line seven, is that card.
	for _, row := range []int{1, 5, 7, 8} {
		if got := m.cardAt(3, top+row); got != 0 {
			t.Fatalf("row %d of the tall card maps to %d, want card 0", row, got)
		}
		if got := m.cardAt(cw+4, top+row); got != 1 {
			t.Fatalf("row %d beside the tall card maps to %d, want the flat card 1", row, got)
		}
	}
	// The next row starts after the tall card's nine lines, not after seven.
	if got := m.cardAt(3, top+10); got != 2 {
		t.Fatalf("the row under the tall card maps to %d, want card 2", got)
	}
	if got := m.cardAt(3, top+9); got != 0 {
		t.Fatalf("a click at the tall card's last line maps to %d, want card 0", got)
	}
	// The box still fits the terminal: the rows' own heights decide how many are drawn.
	if h := lipgloss.Height(m.pickerBox()); h > m.height {
		t.Fatalf("the switcher is %d rows on a %d-row terminal", h, m.height)
	}
	m.height = 30 // three rows of 9+7+7 no longer fit: at most two are drawn, and the box still fits
	if first, rows := m.cardRows(); rows > 2 || first != 0 {
		t.Fatalf("rows on a 30-row terminal: first %d, %d rows", first, rows)
	}
	if h := lipgloss.Height(m.pickerBox()); h > m.height {
		t.Fatalf("the switcher is %d rows on a %d-row terminal", h, m.height)
	}
}

func TestLaunchReopensLastSessionAndFallsBackWhenGone(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("XDG_STATE_HOME", dir)
	saveLastSession("research")
	if got := loadLastSession(); got != "research" {
		t.Fatalf("round trip lost the session: %q", got)
	}
	saveLastSession("\x01bad\nname")
	if got := loadLastSession(); got != "" {
		t.Fatalf("unsanitary name loaded: %q", got)
	}
	m := emberModel{agentName: "resident", defaultAgent: "resident", tab: 7, width: 90, height: 28}
	m.initChat()
	saveLastSession("research")
	openLastSession(&m)
	if m.agentName != "research" || m.tab != 6 || m.pendingLast != "research" {
		t.Fatal("launch did not reopen the last session")
	}
	next, _ := m.Update(residentSessionsMsg{agent: "research", names: []string{"resident", "research"}})
	m = next.(emberModel)
	if m.tab != 6 || m.pendingLast != "" || m.agentName != "research" {
		t.Fatal("an existing last session was rejected")
	}
	m2 := emberModel{agentName: "resident", defaultAgent: "resident", tab: 7, width: 90, height: 28}
	m2.initChat()
	saveLastSession("ghost")
	openLastSession(&m2)
	next, _ = m2.Update(residentSessionsMsg{agent: "ghost", names: []string{"resident"}})
	m2 = next.(emberModel)
	if m2.tab != 6 || !m2.chat.picker || m2.agentName != "resident" || !m2.chat.ready {
		t.Fatal("a vanished session did not fall back to the chat with the session picker open")
	}
	m3 := emberModel{agentName: "resident", defaultAgent: "resident", tab: 7, width: 90, height: 28}
	m3.initChat()
	openLastSession(&m3)
	if m3.pendingLast == "" {
		t.Fatal("fixture broken: no pending last session")
	}
	next, _ = m3.Update(residentSessionsMsg{agent: "ghost", err: "no such resident"})
	m3 = next.(emberModel)
	if m3.tab != 6 || !m3.chat.picker || m3.agentName != "resident" || m3.pendingLast != "" {
		t.Fatal("an unresolvable last session did not fall back to the chat's session picker")
	}
}

func TestChatFrameStaysSlimWithHintsAndSwitcher(t *testing.T) {
	for _, size := range [][2]int{{40, 16}, {110, 32}} {
		m := chatFixture(t)
		m.width, m.height = size[0], size[1]
		for i := 2; i < 60; i++ {
			m.receiveResident(residentMsg{agent: "resident", status: m.resident,
				events: []residentEvent{{Seq: i, Goal: "original", Kind: "assistant", Data: map[string]any{"content": "text line"}}}})
		}
		m.chat.compose.SetValue("/s")
		m.syncChat() // (typing syncs the frame; the menu above the composer takes its rows from the transcript)
		frame := ansi.Strip(m.render())
		rows := strings.Split(frame, "\n")
		if len(rows) > size[1] {
			t.Fatalf("%v: %d lines overflow the terminal", size, len(rows))
		}
		for _, row := range rows {
			if ansi.StringWidth(row) > size[0] {
				t.Fatalf("%v: line too wide: %q", size, row)
			}
		}
		if !strings.Contains(frame, "/session") || (size[1] >= 32 && !strings.Contains(frame, "every session as a card")) {
			t.Fatalf("%v: the slash menu (name and what it does) is missing:\n%s", size, frame)
		}
		if len(rows) < 3 {
			t.Fatal("frame lost the header and footer lines")
		}
		if !strings.Contains(frame, "Ctrl+P sessions") && !strings.Contains(frame, "session") {
			t.Fatalf("%v: footer lost the switcher hint", size)
		}
		next, _ := m.chatKey(tea.KeyPressMsg{Code: 'p', Mod: tea.ModCtrl})
		m = next.(emberModel)
		frame = ansi.Strip(m.render())
		if !strings.Contains(frame, "sessions") || !(strings.Contains(frame, "Enter or click switches") || strings.Contains(frame, "↵ switch")) {
			t.Fatalf("%v: switcher panel missing", size)
		}
		for _, row := range strings.Split(frame, "\n") {
			if ansi.StringWidth(row) > size[0] {
				t.Fatalf("%v: switcher line too wide", size)
			}
		}
	}
}

func TestLiveTailShowsThinkingToolsAndTextThenYieldsToTheDurableBlock(t *testing.T) {
	m := chatFixture(t)
	// a turn's first line carries the whole text, later lines carry the suffix
	next, _ := m.Update(residentLiveMsg{agent: "resident", turn: "t1", text: "Half", reasoning: "Weighing options.",
		tools: []string{"terminal"}, reset: true})
	m = next.(emberModel)
	if !m.chat.live.active {
		t.Fatal("the live tail did not start")
	}
	live := ansi.Strip(m.liveBlock(m.width))
	for _, want := range []string{g.agent + " agent", "Weighing options.", g.tool + " terminal", "Half", "live"} {
		if !strings.Contains(live, want) {
			t.Fatalf("live tail missing %q:\n%s", want, live)
		}
	}
	next, _ = m.Update(residentLiveMsg{agent: "resident", turn: "t1", text: " an answer."})
	m = next.(emberModel)
	if !strings.Contains(ansi.Strip(m.liveBlock(m.width)), "Half an answer.") {
		t.Fatal("streamed deltas did not accumulate")
	}
	// the durable reply replaces the tail and shows its reasoning as its own block
	m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{{Seq: 2, Goal: "original",
		Kind: "assistant", Data: map[string]any{"content": "Half an answer.", "reasoning": "Weighing options."}}}})
	if m.chat.live.active {
		t.Fatal("the durable reply must end the live tail")
	}
	durable := ansi.Strip(m.chat.content)
	if !strings.Contains(durable, g.collapsed+" thinking") || !strings.Contains(durable, g.agent+" agent") || !strings.Contains(durable, "Half an answer.") {
		t.Fatalf("durable blocks missing:\n%s", durable)
	}
	if strings.Contains(ansi.Strip(m.liveBlock(m.width)), "Half an answer.") {
		t.Fatal("the live tail outlived the durable block")
	}
}

func TestLiveTailStaysBoundedAndRejectsAnotherVisit(t *testing.T) {
	long := strings.Repeat("word ", 400)
	if got := strings.Count(emberTail(long, 40, 8), "\n"); got > 8 {
		t.Fatalf("live tail kept %d lines", got)
	}
	m := chatFixture(t)
	m.residentEpoch = 3
	next, _ := m.Update(residentLiveMsg{agent: "resident", epoch: 2, turn: "t", text: "ghost", reset: true})
	if next.(emberModel).chat.live.active {
		t.Fatal("a stream from an earlier visit painted the tail")
	}
}

func TestQuickSwitcherScrollsPastTheFirstPageWithoutPanicking(t *testing.T) {
	m := chatFixture(t)
	m.height = 12 // four visible rows, so a ten-session list needs paging
	names := []string{"a", "b", "c", "d", "e", "f", "g", "h", "i", "j"}
	m.sessionNames = names
	m.chat.picker = true
	for sel := range names {
		m.chat.pickerSel = sel
		box := ansi.Strip(m.pickerBox()) // panicked with "slice bounds out of range" before the fix
		if !strings.Contains(box, " "+names[sel]+" ") {
			t.Fatalf("selection %d (%s) is not shown:\n%s", sel, names[sel], box)
		}
	}
}

func TestResidentCommandsWithoutTheCLIReportInsteadOfPanicking(t *testing.T) {
	m := chatFixture(t)
	m.cli = nil
	if cmd := residentCommand(m, []string{"status", "resident", "--json"}, ""); cmd != nil {
		t.Fatal("a missing --cli must not build a command")
	}
	msg := residentSessions(m)()
	if sessions, ok := msg.(residentSessionsMsg); !ok || sessions.err == "" {
		t.Fatalf("sessions without a CLI must report an error, got %#v", msg)
	}
}

// The context level is graded against the compaction trigger, and token counts read at footer density.
func TestContextLevelAndTokenCounts(t *testing.T) {
	if got := humanTokens(999); got != "999" || humanTokens(482000) != "482k" || humanTokens(1048574) != "1.0M" {
		t.Fatalf("token formatting drifted: %s %s %s", humanTokens(999), humanTokens(482000), humanTokens(1048574))
	}
	tests := []struct {
		used, capacity int
		threshold      float64
		level          int
	}{
		{0, 1048574, .85, 0},
		{314573, 1048574, .85, 0},
		{838861, 1048574, .85, 1}, // 80%: within fifteen points of the trigger
		{891288, 1048574, .85, 2}, // at the trigger
	}
	for _, tc := range tests {
		if got := contextBarLevel(tc.used, tc.capacity, tc.threshold); got != tc.level {
			t.Fatalf("level(%d/%d, %.2f) = %d, want %d", tc.used, tc.capacity, tc.threshold, got, tc.level)
		}
	}
	states := map[string]int{"working": 1, "queued": 1, "waiting_model": 1, "listening": 1,
		"waiting": 2, "waiting_user": 2, "paused": 2, "error": 3, "stopped": 0, "completed": 0}
	for state, want := range states {
		if got := contextStateStyle(state); got.Render("#") == emberDim.Render("#") && want != 0 {
			t.Fatalf("state %q rendered in the resting tone", state)
		}
	}
	if contextStateStyle("stopped").Render("#") != emberDim.Render("#") || contextStateStyle("nonsense").Render("#") != emberDim.Render("#") {
		t.Fatal("unknown states must rest in dim")
	}
}

// A brain whose server reports no window (status context null): the footer shows the tokens in use alone with an
// empty bar, never "31K/0", and the context tab says the window is unknown instead of counting tokens against 0.
func TestAnUnknownWindowShowsTheTokensInUseWithoutSlashZero(t *testing.T) {
	m := chatFixture(t)
	m.width = 160
	m.resident.Context, m.resident.ContextUsed = 0, 31_000
	foot := ansi.Strip(m.chatFoot(m.width))
	if !strings.Contains(foot, "31K") || strings.Contains(foot, "31K/") || strings.Contains(foot, "/0") {
		t.Fatalf("an unknown window shows 31K alone:\n%s", foot)
	}
	if !strings.Contains(foot, "31K "+strings.Repeat(g.barEmpty, 8)) {
		t.Fatalf("and an empty bar beside it:\n%s", foot)
	}
	pane := ansi.Strip(m.contextPane())
	if !strings.Contains(pane, "unknown") || !strings.Contains(pane, "31K, measured") || strings.Contains(pane, "(0)") {
		t.Fatalf("the context tab names the window unknown and counts nothing against 0:\n%s", pane)
	}
	if pane := ansi.Strip(m.residentSettingsPane()); !strings.Contains(pane, "unknown") || strings.Contains(pane, "0 tokens") {
		t.Fatalf("the settings tab names the window unknown:\n%s", pane)
	}
	m.resident.Context = 1_048_574
	if foot := ansi.Strip(m.chatFoot(m.width)); !strings.Contains(foot, "31K/1M") {
		t.Fatalf("a known window is shown as before:\n%s", foot)
	}
}

// The measured bar lands in the live footer, warning color included, without
// pushing the frame past its width.
func TestChatFooterCarriesTheMeasuredContextBar(t *testing.T) {
	m := chatFixture(t)
	m.resident.ContextUsed = 891288 // at the trigger: hot
	m.resident.TokPerS = 91.4       // the daemon's last measured decode speed
	raw := m.render()
	frame := ansi.Strip(raw)
	if !strings.Contains(frame, "891K/1M") || !strings.Contains(frame, "91 tok/s") {
		t.Fatalf("footer lost the measured bar:\n%s", frame)
	}
	if !strings.Contains(raw, emberCtxHot.Render(strings.Repeat(g.bar, 7))) {
		t.Fatal("at the compaction trigger the bar must be hot")
	}
	for _, row := range strings.Split(frame, "\n") {
		if ansi.StringWidth(row) > m.width {
			t.Fatalf("footer line too wide: %q", row)
		}
	}
}

// A Caminus brain's speeds are the engine's own, read and write apart; a brain that reports none keeps Ember's
// estimate, which says so. The footer drops the read speed first when narrow, the session card shows the write
// speed, and the info page says where the numbers come from.
func TestFooterShowsTheEnginesOwnSpeeds(t *testing.T) {
	m := chatFixture(t)
	m.width = 160
	m.resident.ContextUsed = 52000
	m.resident.TokPerS, m.resident.PromptTokPerS, m.resident.SpeedSource = 62.4, 1240.2, "engine"
	if foot := ansi.Strip(m.chatFoot(160)); !strings.Contains(foot, "read 1,240 · write 62 tok/s") || strings.Contains(foot, "est.") {
		t.Fatalf("the footer shows the engine's read and write speeds:\n%s", foot)
	}
	if foot := ansi.Strip(m.chatFoot(100)); !strings.Contains(foot, "write 62 tok/s") || strings.Contains(foot, "read 1,240") {
		t.Fatalf("a narrow footer keeps the write speed and drops the read speed:\n%s", foot)
	}
	for _, w := range []int{100, 160} {
		for _, row := range strings.Split(ansi.Strip(m.chatFoot(w)), "\n") {
			if ansi.StringWidth(row) > w {
				t.Fatalf("footer line too wide at %d: %q", w, row)
			}
		}
	}
	if got := m.resident.speed().long(); got != "read 1,240 · write 62 tok/s (the Caminus engine's own; last reply)" {
		t.Fatalf("info page speed row: %q", got)
	}
	m.resident.SpeedLive = true
	if got := m.resident.speed().long(); !strings.Contains(got, "write live, read last reply") {
		t.Fatalf("a live write speed says so: %q", got)
	}
	if got := (replySpeed{write: 62, read: 1240, source: "engine"}).short(true); got != "write 62 tok/s" {
		t.Fatalf("the session card's speed: %q", got)
	}
	if got := (replySpeed{read: 980, source: "engine"}).short(true); got != "read 980 tok/s" {
		t.Fatalf("a reply that only read keeps its read speed even when narrow: %q", got)
	}
	m.resident.SpeedSource, m.resident.PromptTokPerS, m.resident.SpeedLive = "estimate", 0, false
	if foot := ansi.Strip(m.chatFoot(160)); !strings.Contains(foot, "~62 tok/s est.") || strings.Contains(foot, "write") {
		t.Fatalf("an estimate is labelled as one:\n%s", foot)
	}
	m.resident.SpeedSource = "" // a resident from before sources were kept: its figure is an estimate
	if got := m.resident.speed().long(); got != "~62 tok/s est. (estimated by Ember: tokens over the time they streamed; last reply)" {
		t.Fatalf("an older resident's speed reads as an estimate: %q", got)
	}
}

func TestSlashPrefixedMessageSendsVerbatimWithDoubleSlash(t *testing.T) {
	m := chatFixture(t)
	m.chat.compose.SetValue("//tmp is full, the build failed")
	next, _ := m.submitCompose()
	m = next.(emberModel)
	if m.msg != "" || !m.chat.sending {
		t.Fatalf("//text must be sent as a message, got msg=%q sending=%v", m.msg, m.chat.sending)
	}
	m2 := chatFixture(t)
	m2.chat.compose.SetValue("/tmp is full")
	next, _ = m2.submitCompose()
	m2 = next.(emberModel)
	if !strings.Contains(m2.msg, "Unknown command") || m2.chat.sending {
		t.Fatalf("an unknown command must be reported, not sent: msg=%q sending=%v", m2.msg, m2.chat.sending)
	}
}

func TestMergedAwayCommandsAreGoneAndKeepTheTranscript(t *testing.T) {
	m := chatFixture(t)
	m.sessionNames = []string{"resident", "research"}
	m.receiveResident(residentMsg{agent: "resident", status: m.resident,
		events: []residentEvent{{Seq: 2, Goal: "original", Kind: "assistant", Data: map[string]any{"content": "keep me"}}}})
	before := len(m.residentEvents)
	// switching, creating and stopping sessions live in the switcher now; the rest merged into another command
	for _, gone := range []string{"/session research", "/agent research", "/newsession x", "/agents", "/stop", "/requests",
		"/settings", "/glyphs ascii", "/recap", "/models"} {
		m.chat.compose.SetValue(gone)
		next, _ := m.submitCompose()
		m = next.(emberModel)
		if m.agentName != "resident" || len(m.residentEvents) != before || !strings.Contains(ansi.Strip(m.chat.content), "keep me") {
			t.Fatalf("%s acted or cleared the transcript", gone)
		}
		if !strings.Contains(m.msg, "Unknown command") {
			t.Fatalf("%s is not a command any more: %q", gone, m.msg)
		}
		if len(slashMatches(strings.Fields(gone)[0])) > 0 && slices.Contains(slashMatches(strings.Fields(gone)[0]), strings.Fields(gone)[0]) {
			t.Fatalf("%s is still in the menu", gone)
		}
	}
	// /plan TEXT starts a plan-first goal (it was /goal --plan TEXT), even when TEXT starts with a verdict's word
	for _, text := range []string{"tidy the README", "revise the README for 0.3"} {
		m.chat.sending = false
		m.chat.compose.SetValue("/plan " + text)
		next, cmd := m.submitCompose()
		m = next.(emberModel)
		if !m.chat.sending || !m.chat.newGoal || cmd == nil || strings.Contains(m.msg, "no plan is waiting") {
			t.Fatalf("/plan %s sends a plan-first goal (sending %v, msg %q)", text, m.chat.sending, m.msg)
		}
	}
	// with a plan waiting, revise answers it
	m.chat.sending = false
	m.resident.Goals = append(m.resident.Goals, residentGoal{ID: "p1", State: "waiting_plan"})
	m.chat.compose.SetValue("/plan revise smaller steps")
	next, _ := m.submitCompose()
	if next.(emberModel).chat.sending && next.(emberModel).chat.newGoal {
		t.Fatal("with a plan waiting, /plan revise answers it instead of starting a goal")
	}
}

func TestTruncatedReplyShowsWhatTheModelWroteBeforeItStopped(t *testing.T) {
	m := chatFixture(t)
	m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{{Seq: 2, Goal: "original",
		Kind: "model_truncated", Data: map[string]any{
			"error":   "the reply ended before it was complete; nothing was executed",
			"partial": map[string]any{"content": "Half an answer"}}}}})
	block := ansi.Strip(m.chat.content)
	if !strings.Contains(block, "Half an answer") {
		t.Fatalf("the partial reply is not shown:\n%s", block)
	}
	if !strings.Contains(block, "before it was complete") {
		t.Fatalf("the reason is not shown:\n%s", block)
	}
}

// liveWindow is the visible body of the live block, without its border or label line.
func liveWindow(m emberModel) string {
	body := m.chat.live.body(m.width - 4)
	top := m.liveTop(len(body))
	return strings.Join(body[top:min(top+m.liveHeight(), len(body))], "\n")
}

func TestLiveWindowScrollsAndHoldsWhileTheReplyKeepsArriving(t *testing.T) {
	m := chatFixture(t)
	m.height = 30
	next, _ := m.Update(residentLiveMsg{agent: "resident", turn: "t1",
		reasoning: strings.Repeat("thinking line ", 200), reset: true})
	m = next.(emberModel)
	if !strings.Contains(ansi.Strip(m.liveBlock(m.width)), g.agent+" thinking") || !strings.Contains(ansi.Strip(m.liveBlock(m.width)), "live ·") {
		t.Fatalf("the live window is not following:\n%s", ansi.Strip(m.liveBlock(m.width)))
	}
	m.scrollLive(-8)
	held := ansi.Strip(m.liveBlock(m.width))
	if !strings.Contains(held, "held") {
		t.Fatalf("scrolling did not hold the window:\n%s", held)
	}
	// more of the reply arrives: the held window must keep showing the same lines
	before := liveWindow(m)
	next, _ = m.Update(residentLiveMsg{agent: "resident", turn: "t1", text: "and now an answer"})
	m = next.(emberModel)
	if after := liveWindow(m); after != before {
		t.Fatalf("the held window moved while text arrived:\n%s\n---\n%s", before, after)
	}
	// Ctrl+T resumes following, so the newest text is visible again
	next, _ = m.chatKey(tea.KeyPressMsg{Code: 't', Mod: tea.ModCtrl})
	m = next.(emberModel)
	if m.chat.live.hold {
		t.Fatal("Ctrl+T did not resume following")
	}
	if !strings.Contains(ansi.Strip(m.liveBlock(m.width)), "and now an answer") {
		t.Fatal("the resumed window does not show the newest text")
	}
	// scrolling back to the bottom resumes too
	m.scrollLive(-4)
	m.scrollLive(100)
	if m.chat.live.hold {
		t.Fatal("scrolling to the bottom must resume following")
	}
}

func TestEmbersBoxKeepsOneSizeGeneratingOrNot(t *testing.T) {
	m := chatFixture(t)
	m.height = 40
	m.residentEvents = append(m.residentEvents, residentEvent{Seq: 800, Goal: "original", Kind: "assistant", Data: map[string]any{"reasoning": "an earlier thought"}})
	m.syncChat()
	idle := lipgloss.Height(m.liveBlock(m.width))
	next, _ := m.Update(residentLiveMsg{agent: "resident", turn: "t1", reasoning: "short", reset: true})
	m = next.(emberModel)
	short := lipgloss.Height(m.liveBlock(m.width))
	next, _ = m.Update(residentLiveMsg{agent: "resident", turn: "t1", reasoning: strings.Repeat("thinking about it ", 60)})
	m = next.(emberModel)
	long := lipgloss.Height(m.liveBlock(m.width))
	if idle != short || short != long || long != thoughtRows+1 { // (a heading and the rows: no frame)
		t.Fatalf("one size: idle %d, a short thought %d, a long one %d (want %d)", idle, short, long, thoughtRows+1)
	}
	body, transcript := m.bodyHeight(), m.chat.transcript.Height()
	if transcript < body-long-2 || transcript > body-long+2 {
		t.Fatalf("transcript is %d lines, expected about %d", transcript, body-long)
	}
}

// sgr is the escape a color renders as, so a test can assert a palette role without hardcoding its hex.
func sgr(color color.Color) string {
	out := lipgloss.NewStyle().Foreground(color).Render("x")
	return strings.SplitN(out, "x", 2)[0]
}

func TestLiveTextIsColoredLikeTheTranscript(t *testing.T) {
	m := chatFixture(t)
	m.chat.live = residentLive{active: true, turn: "t1", text: "run `go test ./...` now", tools: []string{"terminal"}}
	block := m.liveBlock(m.width)
	if !strings.Contains(block, sgr(cTeal)) {
		t.Fatalf("inline code is not colored:\n%q", block)
	}
	if !strings.Contains(block, sgr(cOrange)) {
		t.Fatalf("the running tool is not colored:\n%q", block)
	}
}

func TestEachEventIsFramedAsACardWithItsBodyBehindARule(t *testing.T) {
	m := chatFixture(t)
	m.height = 30
	m.residentEvents = []residentEvent{
		{Seq: 1, Goal: "g1", Kind: "goal_queued", Data: map[string]any{"prompt": "fix the build"}},
		{Seq: 2, Goal: "g1", Kind: "assistant", Data: map[string]any{"content": "on it"}},
	}
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	lines := strings.Split(ansi.Strip(m.chat.content), "\n")
	if !strings.HasPrefix(lines[0], g.user+" you · goal") {
		t.Fatalf("the first line is not the goal's label: %q", lines[0])
	}
	if !strings.HasPrefix(lines[1], "│ fix the build") {
		t.Fatalf("the body is not behind the card rule: %q", lines[1])
	}
	var seen bool
	for _, ln := range lines {
		if strings.HasPrefix(ln, g.agent+" agent") {
			seen = true
		}
	}
	if !seen {
		t.Fatalf("the reply has no label:\n%s", strings.Join(lines, "\n"))
	}
}

// cardMarkdownDoc is a Markdown document as a terminal prints it (cat of a notes file): a heading, a quote holding a
// heading, bold, inline code, a table and a fence, then a fence of its own.
const cardMarkdownDoc = "### 3.1 The fix: **count every row, keep the format**\n\n" +
	"> #### The short version\n>\n> **The slice `items[1:]` skips the first row, so `total` is low.**\n>\n" +
	"> | | rows `n` | total `t` |\n> |---|---|---|\n> | before | **3** | **71.51** |\n> | after | **4** | **93.11** |\n>\n" +
	"> ```\n> python3 -m unittest -q   # Ran 4 tests in 0.002s\n> ```\n>\n> The `test_inventory.py` run is the **only** check.\n\n" +
	"```python\ndef total_value(items):\n    return round(sum(qty * price for _, qty, price in items), 2)\n```\n"

// Only text that is clearly Markdown is drawn as Markdown: two marks at line starts (a table counts two). Shell output
// with *, _ and # comments, a diff or grep of a .md, YAML, a REPL stay as they are.
func TestLooksLikeMarkdownOnlyForClearMarkdown(t *testing.T) {
	for _, md := range []string{
		cardMarkdownDoc,
		"| model | tok/s |\n|:---|---:|\n| swift | 42 |\n",             // a table alone (a tool printing one)
		"## Build\n\nRun it:\n\n```sh\nmake\n```\n",                    // a heading and a fence
		"## Notes\n> one\n> two\n",                                     // a heading and quote lines
		"> ## quoted heading\n> | a | b |\n> |---|---|\n> | 1 | 2 |\n", // marks inside a quote
	} {
		if !looksLikeMarkdown(md) {
			t.Errorf("not taken as Markdown:\n%s", md)
		}
	}
	for _, raw := range []string{
		"#!/bin/sh\n# build everything\n## step 1\nmake -j8 *.o\n## step 2\nrm -f __pycache__/*.pyc\n", // a script's comments
		"--- a/README.md\n+++ b/README.md\n@@ -1,4 +1,4 @@\n ## Install\n-| a | b |\n+| a | c |\n |---|---|\n ```\n ```\n",
		"README.md:3:## Install\nREADME.md:9:| a | b |\nREADME.md:10:|---|---|\n",
		"name: build\non: [push]\njobs:\n  test:\n    # the CPU suites\n    runs-on: ubuntu-latest\n",
		">>> print('**bold**')\n**bold**\n>>> 2 * 3\n6\n",
		"## Results\ntotal_value: **93.11** (was _71.51_)\n* 4 tests passed\n",
		"FAILED (failures=1)\n# 3 of 4\n> not a quote? \n",
		mixedOutput, // a log around one table: not mostly Markdown
	} {
		if looksLikeMarkdown(raw) {
			t.Errorf("ordinary output taken as Markdown:\n%s", raw)
		}
	}
}

// markdownCardChat: a terminal call whose output is cardMarkdownDoc, then one whose output is shell text with *, _
// and #, in the everything view (Ctrl+O).
func markdownCardChat(t *testing.T, w, h int) emberModel {
	t.Helper()
	m := chatFixture(t)
	m.width, m.height = w, h
	m.chat.cards, m.chat.expanded, m.chat.full = true, true, true
	call := func(id, cmd string) map[string]any {
		return map[string]any{"tool_calls": []any{map[string]any{"id": id, "type": "function",
			"function": map[string]any{"name": "terminal", "arguments": `{"command": "` + cmd + `"}`}}}}
	}
	m.residentEvents = append(m.residentEvents,
		residentEvent{Seq: 2, Goal: "original", Kind: "assistant", Data: call("c1", "cat NOTES.md")},
		residentEvent{Seq: 3, Goal: "original", Kind: "tool_result", Data: map[string]any{"name": "terminal", "call_id": "c1",
			"result": map[string]any{"exit_code": 0.0, "output": cardMarkdownDoc}}},
		residentEvent{Seq: 4, Goal: "original", Kind: "assistant", Data: call("c2", "make")},
		residentEvent{Seq: 5, Goal: "original", Kind: "tool_result", Data: map[string]any{"name": "terminal", "call_id": "c2",
			"result": map[string]any{"exit_code": 0.0, "output": "# build\n## step 1\ncc -o *.o __init__.c\n"}}})
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	return m
}

// compactView switches m to the compact view with the Markdown card (Seq 3) opened by a click.
func compactView(m emberModel) emberModel {
	m.chat.cards, m.chat.expanded, m.chat.full = false, false, false
	m.chat.content, m.chat.rendered = "", 0
	m.syncChat()
	return m.toggleCard(3)
}

// An open card whose output is Markdown draws it rendered (heading, quote, table, fences, bold and code without their
// marks), within the transcript's width at every width, in both views; shell output beside it stays as it is; Ctrl+Y
// shows the source and back.
func TestAnOpenMarkdownCardRendersAndCtrlYShowsItsSource(t *testing.T) {
	for _, w := range []int{40, 60, 90, 160} {
		for _, view := range []string{"everything", "compact"} {
			m := markdownCardChat(t, w, 80)
			if view == "compact" {
				m = compactView(m)
			}
			plain := ansi.Strip(m.chat.content)
			for _, want := range []string{"The short version", "items[1:]", "93.11", "unittest", "def total_value(items):",
				"# build\n", "## step 1", "cc -o *.o __init__.c"} {
				if !strings.Contains(plain, want) {
					t.Fatalf("%s at %d: want %q in the open cards:\n%s", view, w, want, plain)
				}
			}
			for _, mark := range []string{"### 3.1", "**", "|---|", "> |", "`items", "#### The short", "```"} {
				if strings.Contains(plain, mark) {
					t.Fatalf("%s at %d: the rendered card still shows %q:\n%s", view, w, mark, plain)
				}
			}
			if w >= 90 && (!strings.Contains(plain, "3.1 The fix: count every row, keep the format") || !strings.Contains(plain, "│ 93.11")) {
				t.Fatalf("%s at %d: the heading and the table are drawn:\n%s", view, w, plain)
			}
			tw := m.transcriptWidth(max(20, m.width))
			for _, ln := range strings.Split(m.chat.content, "\n") {
				if ansi.StringWidth(ln) > tw {
					t.Fatalf("%s at %d: a card line passes the transcript's %d cells (%d): %q", view, w, tw, ansi.StringWidth(ln), ansi.Strip(ln))
				}
			}
		}
	}
	m := markdownCardChat(t, 90, 60)
	// the output is sanitised before it is rendered: a program's escape sequences and control bytes never reach the screen
	if out := m.chat.openCardMarkdown(shellCard(cardMarkdownDoc + "\x1b]52;c;cHduZWQ=\x07 \x1b]2;title\x07 \u009b2J \x00 \x1b[2J")); out == "" ||
		strings.ContainsAny(out, "\x07\x00\u009b") || strings.Contains(out, "\x1b]") || strings.Contains(out, "\x1b[2J") {
		t.Fatalf("the rendered output carries the program's control sequences: %q", out)
	}
	next, _ := m.chatKey(tea.KeyPressMsg{Code: 'y', Mod: tea.ModCtrl})
	m = next.(emberModel)
	plain := ansi.Strip(m.chat.content)
	if !strings.Contains(plain, "### 3.1 The fix: **count every row, keep the format**") || !strings.Contains(plain, "> |---|---|---|") ||
		!strings.Contains(m.msg, "source") {
		t.Fatalf("Ctrl+Y shows the source (msg %q):\n%s", m.msg, plain)
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: 'y', Mod: tea.ModCtrl})
	if m = next.(emberModel); strings.Contains(ansi.Strip(m.chat.content), "### 3.1") {
		t.Fatal("a second Ctrl+Y renders it again")
	}
}

// In the compact view a folded card is as it was (its last lines, raw), whichever way Ctrl+Y is set.
func TestAFoldedMarkdownCardStaysAsItWas(t *testing.T) {
	m := markdownCardChat(t, 90, 60)
	m.chat.cards, m.chat.expanded, m.chat.full = false, false, false
	m.chat.content, m.chat.rendered = "", 0
	m.syncChat()
	folded := m.chat.content
	if !strings.Contains(ansi.Strip(folded), "    return round(sum(qty * price for _, qty, price in items), 2)\n    ```") {
		t.Fatalf("the folded card previews its last lines as they are:\n%s", ansi.Strip(folded))
	}
	src := m
	src.chat.mdSource = true
	src.chat.content, src.chat.rendered = "", 0
	src.syncChat()
	if src.chat.content != folded {
		t.Fatal("a folded card changed with the Markdown view")
	}
}

// mixedOutput is a script's log with one table in it (a traceback, build lines, the table, its exit): rendered, it lost
// <stdin> and <module> to the HTML sanitiser, a*b*c's and __init__'s marks to emphasis, and EXIT=0 became a table row.
const mixedOutput = "Traceback (most recent call last):\n  File \"<stdin>\", line 1, in <module>\n    x = a*b*c\n" +
	"ValueError: bad __init__ value\nbuilding foo.o\nbuilding bar.o\n\n| model | tok/s |\n|---|---|\n| swift | 42 |\nEXIT=0\n"

// zzOutputs is markdownCardChat with the given outputs, one terminal card each (Seq 3, 5, ...), in the everything view.
func outputCards(t *testing.T, w, h int, outputs ...string) emberModel {
	t.Helper()
	m := chatFixture(t)
	m.width, m.height = w, h
	m.chat.cards, m.chat.expanded, m.chat.full = true, true, true
	for i, out := range outputs {
		id := fmt.Sprintf("o%d", i)
		m.residentEvents = append(m.residentEvents,
			residentEvent{Seq: 2 + 2*i, Goal: "original", Kind: "assistant", Data: map[string]any{"tool_calls": []any{map[string]any{"id": id,
				"type": "function", "function": map[string]any{"name": "terminal", "arguments": `{"command": "cat ` + id + `.md"}`}}}}},
			residentEvent{Seq: 3 + 2*i, Goal: "original", Kind: "tool_result", Data: map[string]any{"name": "terminal", "call_id": id,
				"result": map[string]any{"exit_code": 0.0, "output": out}}})
	}
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	return m
}

// glamour turns HTML entities back into the bytes they name (&#27; is ESC), after the text was sanitised: what it
// draws is filtered again, so no APC, DCS, OSC (titles, the clipboard, OSC 8 links), cursor or screen sequence, C0 or
// C1 control or bidi override reaches the screen, from a card or from a reply. SGR colour stays.
func TestRenderedMarkdownSendsTheTerminalOnlyTextAndColour(t *testing.T) {
	evil := "kitty &#27;&#95;Ga=q,i=1;AAAA&#27;&#92; dcs &#27;P+q544e&#27;&#92; osc &#27;]52;c;aGk=&#7; title &#27;]0;t&#7; " +
		"csi &#27;[2J c1 &#x9b;31m bidi &#x202E;txt.exe &#x2066;iso&#x2069; `&#27;[5m` ~~&#27;]0;x&#7;~~ [link](https://example.com/&#27;x)"
	reply := chatFixture(t)
	reply.width, reply.height = 100, 40
	reply.residentEvents = append(reply.residentEvents, residentEvent{Seq: 2, Goal: "original", Kind: "assistant",
		Data: map[string]any{"content": "## Notes\n\n" + evil}})
	reply.chat.rendered, reply.chat.content = 0, ""
	reply.syncChat()
	card := outputCards(t, 100, 40, "## Notes\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"+evil+"\n")
	for name, m := range map[string]emberModel{"reply": reply, "card": card} {
		m.chat.transcript.GotoTop()
		screen := m.render()
		if !strings.Contains(ansi.Strip(screen), "txt.exe") || !strings.Contains(screen, "\x1b[") {
			t.Fatalf("%s: not rendered:\n%s", name, ansi.Strip(screen))
		}
		for _, bad := range []string{"\x1b_", "\x1bP", "\x1b]", "\x1b[2J", "\x1b[5m\x1b", "\x07", "\u009b", "\u202e", "\u2066", "\u2069"} {
			if strings.Contains(screen, bad) {
				t.Fatalf("%s: %q reached the screen:\n%q", name, bad, screen)
			}
		}
		for i := 0; i < len(screen); i++ {
			if screen[i] == 0x1b && (i+1 >= len(screen) || screen[i+1] != '[') {
				t.Fatalf("%s: an escape that is not a CSI reached the screen: %q", name, screen[i:min(len(screen), i+12)])
			}
		}
	}
	if got := screenSafe("a\x1b[1;38;2;1;2;3mb\x1b[0m\x1b[2Jc\x1b]8;;http://x\x1b\\d\x1b_G\x1b\\e\u202e\x00\tf\n"); got !=
		"a\x1b[1;38;2;1;2;3mb\x1b[0mcde\\u202e\\x00\tf\n" {
		t.Fatalf("screenSafe kept or dropped the wrong things: %q", got)
	}
}

// shellCard is a ! command's card with this output.
func shellCard(output string) residentEvent {
	return residentEvent{Kind: "shell", Data: map[string]any{"output": output}}
}

// Deep quote or list nesting made glamour take seconds (a table and 200 > on one line: 3.8 s; 800: never), on the UI's
// goroutine: past mdMaxDepth the card stays as it is, and a reply too, at once.
func TestDeeplyNestedMarkdownStaysAsItIsAtOnce(t *testing.T) {
	tbl := "| a | b |\n|---|---|\n| 1 | 2 |\n\n"
	m := outputCards(t, 100, 40)
	for name, text := range map[string]string{
		"quotes": tbl + strings.Repeat(">", 800) + " x\n",
		"lists":  tbl + strings.Repeat("- ", 200) + "x\n",
		"indent": tbl + "## deep\n" + strings.Repeat("  ", 400) + "- x\n",
		"mixed":  tbl + strings.Repeat("> - ", 100) + "x\n",
	} {
		start := time.Now()
		card := m.chat.openCardMarkdown(shellCard(text))
		reply := m.chat.renderMarkdown(text)
		if took := time.Since(start); took > 100*time.Millisecond {
			t.Fatalf("%s: %v to decide", name, took)
		}
		if card != "" || reply != residentText(text) {
			t.Fatalf("%s: rendered past the nesting bound", name)
		}
	}
	if m.chat.openCardMarkdown(shellCard(tbl+"> > > - - x\n")) == "" {
		t.Fatal("shallow nesting is rendered")
	}
}

// Each card's text is drawn once per renderer: a redraw (Ctrl+O, Ctrl+Y, a click, a state change) reads the cache (a
// table of 4990 rows took 0.57 s to draw, on every redraw); a new width or theme makes a new renderer and cache.
func TestARenderedCardIsDrawnOncePerRenderer(t *testing.T) {
	m := markdownCardChat(t, 90, 60)
	if _, ok := m.chat.mdCache[mdKey{cardMarkdownDoc, false}]; !ok {
		t.Fatal("the drawing is not cached")
	}
	m.chat.mdCache[mdKey{cardMarkdownDoc, false}] = "SENTINEL-DRAWING"
	m = m.redrawInPlace()
	if !strings.Contains(ansi.Strip(m.chat.content), "SENTINEL-DRAWING") {
		t.Fatal("a redraw rendered the card again")
	}
	m.width = 120
	m.syncChat()
	if strings.Contains(ansi.Strip(m.chat.content), "SENTINEL-DRAWING") {
		t.Fatal("a new width kept the old drawing")
	}
}

// A command's output keeps its line breaks and every character: <tags> are text, links are plain (no OSC 8, no link
// colour); and a log around a table stays as it is.
func TestARenderedCardKeepsTheOutputsText(t *testing.T) {
	doc := "## Run\n\n| step | result |\n|---|---|\n| build | ok |\n\nFile \"<stdin>\", line 1, in <module>\nsecond line\n\n" +
		"See [the docs](https://example.com/docs).\n"
	m := outputCards(t, 100, 60, doc, mixedOutput)
	plain := ansi.Strip(m.chat.content)
	for _, want := range []string{"File \"<stdin>\", line 1, in <module>\n", "second line", "the docs",
		"  File \"<stdin>\", line 1, in <module>", "x = a*b*c", "bad __init__ value", "EXIT=0", "| model | tok/s |"} {
		if !strings.Contains(plain, want) {
			t.Fatalf("want %q:\n%s", want, plain)
		}
	}
	if strings.Contains(m.chat.content, "\x1b]8;") {
		t.Fatal("a link from command output is clickable")
	}
}

// Ctrl+Y keeps the card being read in view: anchored on the card at the top of the view, not a share of the history
// (with long rendered cards above and below, the share put it off screen).
func TestCtrlYKeepsTheCardBeingReadInView(t *testing.T) {
	big := "## Big\n\n"
	for i := 0; i < 150; i++ {
		big += fmt.Sprintf("- item %d, one long sentence that goes on for a while and wraps when it is rendered at this width.\n", i)
	}
	big += "\n```\ncode\n```\n"
	m := outputCards(t, 90, 30, big, "## Target\n\n| target | here |\n|---|---|\n| TARGETCELL | 1 |\n", big)
	at := slices.IndexFunc(strings.Split(ansi.Strip(m.chat.transcript.GetContent()), "\n"), func(l string) bool { return strings.Contains(l, "TARGETCELL") })
	m.chat.transcript.SetYOffset(at - 2)
	for range 2 {
		next, _ := m.chatKey(tea.KeyPressMsg{Code: 'y', Mod: tea.ModCtrl})
		if m = next.(emberModel); !strings.Contains(ansi.Strip(m.render()), "TARGETCELL") {
			t.Fatalf("Ctrl+Y moved the card being read off screen (source view %v)", m.chat.mdSource)
		}
	}
}

// A drag over a rendered card copies its Markdown source, not the drawn table and rules; text around it as drawn. In
// both views (their heads and rules differ).
func TestCopyingARenderedMarkdownCardGivesItsSource(t *testing.T) {
	for _, view := range []string{"everything", "compact"} {
		m, head := markdownCardChat(t, 90, 80), "output  terminal"
		if view == "compact" {
			m, head = compactView(m), "terminal  $ cat NOTES.md"
		}
		m.chat.transcript.GotoTop()
		_, got := dragOver(t, m, head, "cc -o *.o __init__.c")
		if !strings.Contains(got, strings.TrimRight(cardMarkdownDoc, "\n")) {
			t.Fatalf("%s: the copy is not the card's source:\n%s", view, got)
		}
		if !strings.Contains(got, head) || !strings.Contains(got, "cc -o *.o __init__.c") || strings.Contains(got, "│ 93.11") {
			t.Fatalf("%s: the copy keeps the heads and the raw card as drawn, the rendered body as its source:\n%s", view, got)
		}
	}
}

// A table's header and cells read in the body's text colour in every built-in theme, and that colour reads on the
// theme's background (WCAG AA, 4.5:1): they were in the chrome grey, barely visible on a dark background.
func TestMarkdownTablesUseTheBodyTextColourInEveryTheme(t *testing.T) {
	themeFixture(t)
	lum := func(hex string) float64 {
		r, g, b, ok := hexRGB(hex)
		if !ok {
			return -1
		}
		ch := func(v uint8) float64 {
			c := float64(v) / 255
			if c <= 0.03928 {
				return c / 12.92
			}
			return math.Pow((c+0.055)/1.055, 2.4)
		}
		return 0.2126*ch(r) + 0.7152*ch(g) + 0.0722*ch(b)
	}
	sgrBefore := func(out, word string) string { // the last colour set before word
		i := strings.Index(out, word)
		if i < 0 {
			t.Fatalf("%q not rendered:\n%q", word, out)
		}
		j := strings.LastIndex(out[:i], "38;2;")
		if j < 0 {
			return ""
		}
		return out[j : j+strings.IndexByte(out[j:], 'm')]
	}
	for _, name := range themeNames() {
		if err := themeLoad(name); err != nil {
			t.Fatal(name, err)
		}
		r, err := glamour.NewTermRenderer(glamour.WithStyles(emberMarkdownStyle()), glamour.WithWordWrap(80))
		if err != nil {
			t.Fatal(err)
		}
		out, err := r.Render("Plainword before the table.\n\n| Headword | Other |\n|---|---|\n| Cellword | x |\n")
		if err != nil {
			t.Fatal(err)
		}
		body := sgrBefore(out, "Plainword")
		if body == "" || sgrBefore(out, "Headword") != body || sgrBefore(out, "Cellword") != body {
			t.Fatalf("%s: the table's header and cells are not in the body text colour (%q):\n%q", name, body, out)
		}
		if fg, bg := lum(themeRole("text")), lum(themeRole("bg")); fg >= 0 && bg >= 0 {
			if ratio := (max(fg, bg) + 0.05) / (min(fg, bg) + 0.05); ratio < 4.5 {
				t.Fatalf("%s: text on its background is %.2f:1, under 4.5:1", name, ratio)
			}
		}
	}
}

func TestMarkdownColorsFencedCodeWithTheNordTheme(t *testing.T) {
	r, err := glamour.NewTermRenderer(glamour.WithStyles(emberMarkdownStyle()), glamour.WithWordWrap(80))
	if err != nil {
		t.Fatal(err)
	}
	out, err := r.Render("```go\nfunc main() { println(\"hi\", 42) }\n```\n")
	if err != nil {
		t.Fatal(err)
	}
	if spans := strings.Count(out, "38;2;"); spans < 3 {
		t.Fatalf("fenced code has %d colored spans, expected syntax coloring:\n%q", spans, out)
	}
}

// themeFixture saves the panel's theme state and restores it after the test;
// the theme is global and no test may leave a switched palette behind.
func themeFixture(tb testing.TB) {
	tb.Helper()
	saved := themeCurrent
	tb.Cleanup(func() {
		themeCurrent = saved
		applyThemeStyles()
	})
}

func TestThemeParsesTheEmbeddedCaminusFile(t *testing.T) {
	data, err := fs.ReadFile(themeFS, "themes/caminus.theme")
	if err != nil {
		t.Fatal(err)
	}
	got, bad := parseTheme(data)
	if len(bad) != 0 {
		t.Fatalf("the built-in caminus theme has bad lines: %v", bad)
	}
	for _, role := range []string{"text", "accent", "ok", "warn", "action", "hot", "user", "chrome", "code_theme"} {
		if got[role] == "" {
			t.Fatalf("the built-in caminus theme does not set %s", role)
		}
	}
}

func TestThemeLoadSwitchesRolesAndStyles(t *testing.T) {
	themeFixture(t)
	before := themeRole("accent")
	if err := themeLoad("nord"); err != nil {
		t.Fatal(err)
	}
	after := themeRole("accent")
	if before == after {
		t.Fatalf("loading nord left accent at %s", after)
	}
	if emberTitle.Render("x") == "" {
		t.Fatal("the rebuilt styles no longer render")
	}
	if themeLoad("no-such-theme") == nil {
		t.Fatal("a nonexistent theme loaded without error")
	}
	if themeRole("accent") != after {
		t.Fatal("a failed load changed the palette")
	}
}

func TestThemeNamesListTheBuiltins(t *testing.T) {
	names := themeNames()
	for _, want := range []string{"caminus", "nord", "catppuccin-mocha", "dracula", "gruvbox-dark", "tokyo-night"} {
		found := false
		for _, n := range names {
			if n == want {
				found = true
			}
		}
		if !found {
			t.Fatalf("%s missing from themeNames: %v", want, names)
		}
	}
}

func TestThemeParseToleratesBtopKeysAndUnknownLines(t *testing.T) {
	text := `# a comment
main_fg = #e5e9f0
title_fg = #88c0d0
cpu_load_start_low = #abcdef
not a mapping at all
code_theme = monokai
`
	got, bad := parseTheme([]byte(text))
	if got["text"] != "#e5e9f0" || got["accent"] != "#88c0d0" || got["code_theme"] != "monokai" {
		t.Fatalf("the aliases or code_theme did not land: %v", got)
	}
	if _, present := got["cpu_load_start_low"]; present {
		t.Fatalf("an unmapped btop key was applied as a role: %v", got)
	}
	if len(bad) != 1 || !strings.Contains(bad[0], "not a mapping") {
		t.Fatalf("only lines that are not key = value should be bad, got %v", bad)
	}
}

func TestThemeSetPersistsAndTheSlashCommandSwitches(t *testing.T) {
	themeFixture(t)
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	m := chatFixture(t)
	tm, _ := m.chatSlash("/theme")
	list := tm.(emberModel)
	if !list.chat.themes.open || !slices.Contains(list.chat.themes.names, "caminus") || !slices.Contains(list.chat.themes.names, "nord") {
		t.Fatalf("/theme opens the theme screen with the themes: %v", list.chat.themes.names)
	}
	tn, _ := m.chatSlash("/theme nope")
	nope := tn.(emberModel)
	if !strings.Contains(nope.msg, "no such theme") {
		t.Fatalf("/theme nope did not report the failure: %q", nope.msg)
	}
	ts, _ := m.chatSlash("/theme nord")
	m = ts.(emberModel)
	// syncChat rebuilds the renderer straight away when markdown was nilled, so
	// the next reply is styled in the new theme, not the old one.
	if m.chat.markdown == nil {
		t.Fatal("/theme nord left the markdown renderer unbuilt")
	}
	if themeRole("accent") != "#88c0d0" {
		t.Fatalf("/theme nord did not switch the palette: %s", themeRole("accent"))
	}
	saved, err := os.ReadFile(filepath.Join(dir, "caminus", "panel-theme"))
	if err != nil || strings.TrimSpace(string(saved)) != "nord" {
		t.Fatalf("the choice was not persisted (err=%v): %q", err, saved)
	}
}

func TestAtAndPlusAreTheOnlyPathMarks(t *testing.T) {
	for _, want := range []string{"@wo", "@", "+work/x", "see @work/", "@~/notes", "+/etc/hosts"} {
		if _, ok := pathToken(want); !ok {
			t.Fatalf("%q is a path word", want)
		}
	}
	for _, no := range []string{"", "/home", "/h", "see work/x", "C++", "a@b.c", "@x ", "x+y", "a\nb @w"} {
		if tok, ok := pathToken(no); ok {
			t.Fatalf("%q is not a path word (got %q)", no, tok)
		}
	}
}

func pathFixture(t *testing.T) emberModel {
	m := chatFixture(t)
	m.resident.Home = "/srv/agent/homes/r"
	m.chat.dirs = map[string][]string{"/srv/agent/homes/r": {"work/", "notes.md", ".hidden"}}
	return m
}

func TestPathsCompleteFromTheAgentsFolderListedOncePerFolder(t *testing.T) {
	m := pathFixture(t)
	if got := m.pathMatches(""); fmt.Sprint(got) != "[work/ notes.md]" {
		t.Fatalf("@ alone lists the agent's folder, folders first, hidden ones hidden: %v", got)
	}
	if got := m.pathMatches("w"); fmt.Sprint(got) != "[work/]" {
		t.Fatalf("a prefix filters: %v", got)
	}
	if got := m.pathMatches("."); fmt.Sprint(got) != "[.hidden]" {
		t.Fatalf("a dot shows hidden entries: %v", got)
	}
	if got := m.pathMatches("work/"); got != nil {
		t.Fatalf("a folder not listed yet shows nothing until its listing arrives: %v", got)
	}
	m.cli = []string{"/bin/true"}
	m.chat.compose.SetValue("@work/")
	m, cmd := m.ensureListing()
	if cmd == nil || !m.chat.dirsPending["/srv/agent/homes/r/work"] {
		t.Fatal("the folder is asked for once")
	}
	if _, again := m.ensureListing(); again != nil {
		t.Fatal("not again while it is on its way")
	}
	next, _ := m.Update(dirListedMsg{agent: m.agentName, dir: "/srv/agent/homes/r/work", entries: []string{"inventory.py"}})
	m = next.(emberModel)
	if got := m.pathMatches("work/"); fmt.Sprint(got) != "[work/inventory.py]" {
		t.Fatalf("then it lists: %v", got)
	}
	if _, again := m.ensureListing(); again != nil {
		t.Fatal("a cached folder is never listed again")
	}
}

func TestTabCompletesAnAtWordAndKeepsItsMark(t *testing.T) {
	m := pathFixture(t)
	m.chat.dirs["/srv/agent/homes/r/work"] = []string{"inventory.py"}
	m.chat.compose.SetValue("look at +w")
	m.chat.compose.Focus()
	next, _ := m.chatDraftKey(tea.KeyPressMsg{Code: tea.KeyTab})
	m = next.(emberModel)
	if m.chat.compose.Value() != "look at +work/" {
		t.Fatalf("Tab takes the folder and keeps the +: %q", m.chat.compose.Value())
	}
	next, _ = m.chatDraftKey(tea.KeyPressMsg{Code: tea.KeyTab})
	m = next.(emberModel)
	if m.chat.compose.Value() != "look at +work/inventory.py" {
		t.Fatalf("Tab descends: %q", m.chat.compose.Value())
	}
}

func TestPlusAttachesAtNamesAndMidWordMarksDoNothing(t *testing.T) {
	m := pathFixture(t)
	script := filepath.Join(t.TempDir(), "fake-caminus")
	// agentRun: caminus ember run -s SCRIPT; the fake prints what it was asked to read
	if err := os.WriteFile(script, []byte("#!/bin/sh\necho \"CONTENT($4)\"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	m.cli = []string{script}
	got := expandAttachments(m, "check +work/inventory.py please")
	if !strings.Contains(got, "work/inventory.py (attached)") || !strings.Contains(got, "Attached work/inventory.py:") ||
		!strings.Contains(got, "/srv/agent/homes/r/work/inventory.py") {
		t.Fatalf("+path attaches the file, read as the agent from its folder:\n%s", got)
	}
	got = expandAttachments(m, "see @work/notes.md")
	if got != "see work/notes.md" {
		t.Fatalf("@path names the path and attaches nothing: %q", got)
	}
	got = expandAttachments(m, "C++ and a@b.c and x+y")
	if got != "C++ and a@b.c and x+y" {
		t.Fatalf("a mark inside a word is plain text: %q", got)
	}
}

func TestChatComposerHintsAboutPathsThematically(t *testing.T) {
	themeFixture(t)
	m := pathFixture(t)
	m.chat.compose.SetValue("@")
	m.height = 40
	// the same framed menu as the commands: the path and what it is, above the composer, not a line inside it
	menu := ansi.Strip(m.chatBottom())
	if !strings.Contains(menu, "work/") || !strings.Contains(menu, "folder") || strings.Contains(ansi.Strip(m.chatComposer()), "Tab completes") {
		t.Fatalf("an @ word opens the completion menu:\n%s", menu)
	}
	m.height = 12 // too short for the menu: the composer names the matches on one line, as before
	if view := m.chatComposer(); !strings.Contains(view, "Tab completes") || !strings.Contains(view, "work/") {
		t.Fatalf("a short terminal keeps the one-line hint:\n%s", view)
	}
	m.chat.compose.SetValue("+zzz")
	if view := m.chatComposer(); !strings.Contains(view, "no match") {
		t.Fatalf("a dead path should announce itself:\n%s", view)
	}
	m.chat.compose.SetValue("see work/x") // a "/" in a sentence opens nothing
	if strings.Contains(ansi.Strip(m.chatBottom()), "folder") || strings.Contains(m.chatComposer(), "Tab completes") {
		t.Fatal("a slash inside a sentence is not a path")
	}
}

// The redesign's transcript: tool calls fold to one line until Ctrl+E opens every card; a failed call stays open
// with its reason; a root request is the inline approval card.
func TestTranscriptCardsFoldOpenAndShowRootInline(t *testing.T) {
	m := chatFixture(t)
	m.height = 40
	m.residentEvents = []residentEvent{
		{Seq: 1, Goal: "g1", Kind: "assistant", Data: map[string]any{"tool_calls": []any{map[string]any{"function": map[string]any{
			"name": "terminal", "arguments": `{"command":"make test\nmake lint"}`}}}}},
		{Seq: 2, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "terminal", "result": map[string]any{
			"output": "41 passed\nall green", "exit_code": float64(0)}}},
		{Seq: 3, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "write", "result": map[string]any{
			"error": "permission denied: /etc/hosts"}}},
		{Seq: 4, Goal: "g1", Kind: "approval_requested", Data: map[string]any{"cmd": "apt-get install -y libcmocka-dev", "reason": "the test needs it"}},
	}
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	folded := ansi.Strip(m.chat.content)
	for _, want := range []string{g.collapsed + " " + g.tool + " terminal  make test …", "exit 0 · 2 lines", "permission denied", "root: apt-get install -y libcmocka-dev"} {
		if !strings.Contains(folded, want) {
			t.Fatalf("folded transcript missing %q:\n%s", want, folded)
		}
	}
	if strings.Contains(folded, "all green") || strings.Contains(folded, "make lint") {
		t.Fatalf("a folded card showed its body:\n%s", folded)
	}
	next, _ := m.chatKey(tea.KeyPressMsg{Code: 'e', Mod: tea.ModCtrl})
	if next.(emberModel).chat.expanded {
		t.Fatal("Ctrl+O is the only expand key: Ctrl+E alone does nothing")
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: 'o', Mod: tea.ModCtrl})
	m = next.(emberModel)
	open := ansi.Strip(m.chat.content)
	if !m.chat.expanded || !strings.Contains(open, "all green") || !strings.Contains(open, "make lint") {
		t.Fatalf("Ctrl+O did not open the cards:\n%s", open)
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: 'o', Mod: tea.ModCtrl})
	if next.(emberModel).chat.expanded {
		t.Fatal("a second Ctrl+O must fold them again")
	}
}

// An edit is a diff card, open while short; a read is one quiet line; their call cards are not repeated.
func TestFileToolsRenderAsDiffAndReadCards(t *testing.T) {
	m := chatFixture(t)
	m.height = 40
	m.residentEvents = []residentEvent{
		{Seq: 1, Goal: "g1", Kind: "assistant", Data: map[string]any{"tool_calls": []any{map[string]any{"function": map[string]any{
			"name": "edit", "arguments": `{"path":"src/parse.c","old":"n > len","new":"n >= len"}`}}}}},
		{Seq: 2, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "edit", "result": map[string]any{
			"path": "src/parse.c", "added": float64(1), "removed": float64(1),
			"diff": "@@ -1,3 +1,3 @@\n int f(void) {\n-    if (n > len) return -1;\n+    if (n >= len) return -1;"}}},
		{Seq: 3, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "read", "result": map[string]any{
			"path": "src/parse.c", "shown": "1-40 of 90", "text": "secret body"}}},
		{Seq: 4, Goal: "g1", Kind: "assistant", Data: map[string]any{"tool_calls": []any{map[string]any{"id": "s1", "function": map[string]any{
			"name": "search", "arguments": `{"pattern":"len","glob":"*.c"}`}}}}},
		{Seq: 5, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "search", "call_id": "s1", "result": map[string]any{
			"path": ".", "matches": float64(1), "files": float64(1), "searched": float64(3), "text": "src/parse.c\n     2:      if (n >= len) return -1;"}}},
		{Seq: 6, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "read", "result": map[string]any{
			"path": "plots/loss.png", "image": map[string]any{"format": "png", "width": float64(640), "height": float64(480)}}}},
	}
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	v := ansi.Strip(m.chat.content)
	// the file's line numbers from the hunk header, the marker, then the code (highlighted, so compare it stripped)
	for _, want := range []string{g.edit + " edit  src/parse.c  ·  +1 −1", "   1   int f(void) {", "   2 -     if (n > len) return -1;",
		"   2 +     if (n >= len) return -1;", "read  src/parse.c  ·  lines 1-40 of 90", "search  “len” in *.c  ·  1 match in 1 file", "read  plots/loss.png  ·  image 640x480"} {
		if !strings.Contains(v, want) {
			t.Fatalf("missing %q:\n%s", want, v)
		}
	}
	if !strings.Contains(m.chat.content, bgSeq(func() string { a, _ := diffPlates(); return a }())) {
		t.Fatal("an added line sits on the tinted plate")
	}
	if strings.Contains(v, "@@") || strings.Contains(v, "secret body") || strings.Count(v, "src/parse.c") != 2 || strings.Contains(v, `"pattern"`) {
		t.Fatalf("hunk headers, read bodies or a repeated call card leaked:\n%s", v)
	}
}

// The selected goal's newest todo list is pinned above the composer while the goal is open; the frame still fits.
func TestTodoIsPinnedAboveTheComposer(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 24
	todo := func(items ...map[string]any) residentEvent {
		raw := make([]any, len(items))
		for i, it := range items {
			raw[i] = it
		}
		return residentEvent{Seq: 9, Goal: "original", Kind: "todo", Data: map[string]any{"items": raw}}
	}
	m.residentEvents = append(m.residentEvents,
		todo(map[string]any{"text": "stale", "state": "pending"}),
		todo(map[string]any{"text": "find the test", "state": "done"}, map[string]any{"text": "fix the bounds", "state": "in_progress"},
			map[string]any{"text": "run the gate", "state": "pending"}))
	m.syncChat()
	frame := ansi.Strip(m.render())
	if !strings.Contains(frame, "Task 2 of 3 ●◐○  fix the bounds") || strings.Contains(frame, "stale") || !strings.Contains(frame, "Now") {
		t.Fatalf("the current task and what is happening now are pinned:\n%s", frame)
	}
	m.chat.group.running, m.chat.group.runningSince = "make test", float64(time.Now().Add(-14*time.Second).Unix())
	if f := ansi.Strip(m.render()); !strings.Contains(f, "Now   running 1") || !strings.Contains(f, "s  make test") {
		t.Fatalf("a running command is named with how long it has run:\n%s", f)
	}
	m.chat.group.running = ""
	if rows := strings.Split(frame, "\n"); len(rows) > m.height {
		t.Fatalf("the pinned line pushed the frame past the terminal: %d rows", len(rows))
	}
	m.resident.Goals[0].State = "completed"
	if strings.Contains(ansi.Strip(m.render()), "fix the bounds") {
		t.Fatal("a finished goal's list must not stay pinned")
	}
}

// A big output moved to a file says so on its card, with the whole size and the path.
func TestSpilledOutputCardNamesTheFile(t *testing.T) {
	m := chatFixture(t)
	m.width = 120
	m.residentEvents = []residentEvent{{Seq: 1, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "terminal", "result": map[string]any{
		"output": "head\n… [90,000 characters omitted] …\ntail", "exit_code": float64(0),
		"saved": []any{map[string]any{"field": "output", "path": "outputs/20261115-terminal-abc-output.txt", "lines": float64(6000)}}}}}}
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	if v := ansi.Strip(m.chat.content); !strings.Contains(v, "exit 0 · 6000 lines → outputs/20261115-terminal-abc-output.txt") {
		t.Fatalf("the card does not name the file:\n%s", v)
	}
}

// A need_you report stands out as a turn; fyi, scheduling and waking are quiet notes.
func TestReportsAndScheduleNotes(t *testing.T) {
	m := chatFixture(t)
	m.height = 40
	m.residentEvents = []residentEvent{
		{Seq: 1, Goal: "g1", Kind: "report", Data: map[string]any{"level": "need_you", "text": "the disk is full"}},
		{Seq: 2, Goal: "g1", Kind: "report", Data: map[string]any{"level": "fyi", "text": "halfway there"}},
		{Seq: 3, Goal: "g1", Kind: "scheduled", Data: map[string]any{"wake_at": float64(1794780000), "note": "check the build"}},
		{Seq: 4, Goal: "g1", Kind: "woke", Data: map[string]any{"note": "check the build"}},
	}
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	v := ansi.Strip(m.chat.content)
	for _, want := range []string{"! needs you", "the disk is full", "fyi: halfway there", "parked until", "check the build", "woke up"} {
		if !strings.Contains(v, want) {
			t.Fatalf("missing %q:\n%s", want, v)
		}
	}
}

// The gate and the judge show their verdicts: a pass is a quiet line, a refusal stays open with its reason.
func TestGateAndJudgeVerdicts(t *testing.T) {
	m := chatFixture(t)
	m.height = 40
	m.residentEvents = []residentEvent{
		{Seq: 1, Goal: "g1", Kind: "gate", Data: map[string]any{"command": "make test", "passed": false, "output": "exit 2\n1 failed"}},
		{Seq: 2, Goal: "g1", Kind: "judged", Data: map[string]any{"verdict": "not_yet", "reason": "no test output shows the fix"}},
		{Seq: 3, Goal: "g1", Kind: "judged", Data: map[string]any{"verdict": "met", "reason": "41 passed"}},
	}
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	v := ansi.Strip(m.chat.content)
	for _, want := range []string{"gate: make test  ·  failed", "1 failed", "judge: not yet", "no test output shows the fix"} {
		if !strings.Contains(v, want) {
			t.Fatalf("missing %q:\n%s", want, v)
		}
	}
	if strings.Contains(v, "41 passed") {
		t.Fatal("a met verdict shows on the finish line, not as its own card")
	}
}

func TestModelsOverlayListsTheCatalogAndPicks(t *testing.T) {
	m := chatFixture(t)
	next, _ := m.chatSlash("/model")
	m = next.(emberModel)
	if !m.chat.models.open || !m.chat.models.loading {
		t.Fatalf("/model alone opens the overlay and asks for the catalog: %+v", m.chat.models)
	}
	ctx, big, out := 202752, 1000000, 16384
	in, outp := 0.6, 2.2
	m = m.modelsLoaded(modelsLoadedMsg{
		models: []catalogModel{
			{ID: "claude-opus-5-5", Provider: "anthropic", Context: &big, Efforts: []string{"low", "medium", "high", "xhigh", "max"}, Thinking: "adaptive", Vision: true},
			{ID: "zai-org/GLM-5.2", Provider: "deepinfra", Context: &ctx, MaxOutput: &out, Efforts: []string{"none", "low", "medium", "high"}, Prices: &catalogPrices{Input: &in, Output: &outp}},
		},
		current: modelCurrent{Model: "zai-org/GLM-5.2", Provider: "deepinfra"},
	})
	if m.chat.models.sel != 1 {
		t.Fatalf("the selection starts on the current model, got %d", m.chat.models.sel)
	}
	view := ansi.Strip(m.renderChat())
	for _, want := range []string{"models  2", "now zai-org/GLM-5.2", "claude-opus-5-5", "anthropic · 1M · effort low/medium/high/xhigh/max · vision",
		"deepinfra · 203K · effort none/low/medium/high · $0.6/$2.2"} {
		if !strings.Contains(view, want) {
			t.Fatalf("overlay misses %q:\n%s", want, view)
		}
	}
	next, _ = m.modelsKey(tea.KeyPressMsg{Code: tea.KeyUp})
	m = next.(emberModel)
	next, cmd := m.modelsKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	m = next.(emberModel)
	if m.chat.models.open || cmd == nil || !strings.Contains(m.msg, "switching to claude-opus-5-5") {
		t.Fatalf("Enter picks the selected model and closes: open=%v msg=%q", m.chat.models.open, m.msg)
	}
	next, cmd = m.chatSlash("/effort high")
	if cmd == nil {
		t.Fatal("/effort LEVEL runs the effort command")
	}
}

func TestRecapCardAndStudioOverlay(t *testing.T) {
	t.Setenv("XDG_STATE_HOME", t.TempDir())
	m := chatFixture(t)
	m = m.receiveRecap(recapMsg{agent: m.agentName, text: "While you were away (1 stretch):\n- 03:10 free time: Sketched a tide pool.", now: 1794790000})
	view := ansi.Strip(m.renderChat())
	if !strings.Contains(view, "While you were away (1 stretch)") || !strings.Contains(view, "Sketched a tide pool.") {
		t.Fatalf("the recap card is missing:\n%s", view)
	}
	next, _ := m.chatKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	m = next.(emberModel)
	if m.chat.recap != "" || loadSeen(m.agentName) != 1794790000 {
		t.Fatalf("Esc dismisses the card and remembers when you looked: recap=%q seen=%v", m.chat.recap, loadSeen(m.agentName))
	}
	next, _ = m.chatSlash("/studio")
	m = next.(emberModel)
	if !m.chat.studio.open {
		t.Fatal("/studio opens the overlay")
	}
	m.chat.studio.loading = false
	m.chat.studio.list = []studioEntry{{Path: "/h/studio/for-you/sketch.svg", Name: "sketch.svg", Mtime: 1794780000, group: "for you"},
		{Path: "/h/journal/2026-11-15.md", Name: "2026-11-15.md", Head: "Tide pools", Mtime: 1794770000, group: "journal"}}
	view = ansi.Strip(m.renderChat())
	for _, want := range []string{"studio  2", "for you", "sketch.svg", "journal", "Tide pools"} {
		if !strings.Contains(view, want) {
			t.Fatalf("studio misses %q:\n%s", want, view)
		}
	}
	next, cmd := m.studioKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	m = next.(emberModel)
	if cmd == nil || m.chat.studio.reading != "/h/studio/for-you/sketch.svg" {
		t.Fatal("Enter reads the selected entry")
	}
}

func TestStatusLineShowsSpendOnAPaidBrain(t *testing.T) {
	m := chatFixture(t)
	if strings.Contains(ansi.Strip(m.renderChat()), "today") {
		t.Fatal("a local brain shows no spend")
	}
	m.resident.SpendToday = 1.25
	m.resident.SpendGoals = map[string]float64{m.chat.target: 0.4}
	view := ansi.Strip(m.renderChat())
	if !strings.Contains(view, "0.40 · 1.25 today") {
		t.Fatalf("the goal's spend and today's are in the status line:\n%s", view)
	}
}

// (#334) the side panel said "listening (free time runs on its own schedule)" and nothing else did; the status
// line's online segment carries that note now that the panel keeps tasks only.
func TestTheStatusLineCarriesTheFreeTimeNote(t *testing.T) {
	old := g
	defer func() { g = old }()
	g = glyphTiers["unicode"]
	m := chatFixture(t)
	// a goal is working: the note is not said (free time runs only with no goal in view)
	m.resident.OnlineS, m.resident.DaemonAlive = 18*60, true
	if foot := ansi.Strip(m.chatFoot(200)); !strings.Contains(foot, "online 18m") || strings.Contains(foot, "free time") {
		t.Fatalf("a working goal is no free time: %q", foot)
	}
	// the goal completed and nothing else is in view: the online segment says free time runs
	m.receiveResident(residentMsg{agent: "resident", status: residentStatus{Name: "resident", Model: "local-model", Context: 1048574,
		DaemonAlive: true, LastEvent: 2, OnlineS: 18 * 60, Goals: []residentGoal{{ID: "original", State: "completed", Prompt: "a goal"}}}})
	if foot := ansi.Strip(m.chatFoot(200)); !strings.Contains(foot, "online 18m") || !strings.Contains(foot, "free time runs on its own schedule") {
		t.Fatalf("the free-time note is gone with the panel's now section: %q", foot)
	}
	// a stopped daemon runs no free time at all, and the online clock hides with it
	m.receiveResident(residentMsg{agent: "resident", status: residentStatus{Name: "resident", Model: "local-model", Context: 1048574,
		DaemonAlive: false, LastEvent: 3, OnlineS: 18 * 60, Goals: []residentGoal{{ID: "original", State: "completed", Prompt: "a goal"}}}})
	if foot := ansi.Strip(m.chatFoot(200)); strings.Contains(foot, "free time") || strings.Contains(foot, "online ") {
		t.Fatalf("a stopped daemon shows no online clock and no free time: %q", foot)
	}
}

// (#334) the free-time note rides in the status line, but it must never push the online clock out. footBar drops the
// newest segment when the line is short of room, so while the note sat inside the clock's segment the longer segment
// took the clock away with it at 160 columns. The clock must read the same with and without the note, at every width.
func TestTheFreeTimeNoteNeverTakesTheOnlineClockWithIt(t *testing.T) {
	old := g
	defer func() { g = old }()
	g = glyphTiers["unicode"]
	plain := status{brain: "local-model", cwd: "~/homes/agent/caminus", used: 1000, window: 1048574,
		usd: -1, usdDay: -1, speed: replySpeed{write: 31, read: 1240, source: "engine"},
		queue: 0, compactions: 0, online: 18 * 60, cacheHit: -1, keys: []string{"ctrl+n new", "tab goals"}}
	noted := plain
	noted.freeTime = true
	shown := 0
	for w := 60; w <= 220; w += 4 {
		without, with := ansi.Strip(statusLine(plain, w)), ansi.Strip(statusLine(noted, w))
		clock := strings.Contains(without, "online 18m")
		if got := strings.Contains(with, "online 18m"); got != clock {
			t.Fatalf("at %d columns the free-time note changed whether the online clock shows (%v with the note, %v without): %q", w, got, clock, with)
		}
		if strings.Contains(with, "free time runs on its own schedule") {
			shown++
			if !clock {
				t.Fatalf("at %d columns the note shows without the clock it belongs to: %q", w, with)
			}
		}
	}
	if shown == 0 {
		t.Fatal("the note never showed at any width: the status line lost it")
	}
}

// (#334) the side panel's now section showed the running command on a wide terminal at any height; the activity
// line took that state over, so its small-terminal height gate must not hide it there now that the panel is gone.
func TestAWideShortTerminalKeepsTheActivityLine(t *testing.T) {
	old := g
	defer func() { g = old }()
	g = glyphTiers["unicode"]
	m := chatFixture(t)
	m.width, m.height = 160, 18
	m.syncChat()
	m.chat.group.running, m.chat.group.runningSince = "make test", float64(time.Now().Unix())
	if m.sideWidth() == 0 {
		t.Fatalf("160 columns must show the side panel (sideWidth %d)", m.sideWidth())
	}
	frame := ansi.Strip(m.render())
	if !strings.Contains(frame, "make test") {
		t.Fatalf("a wide terminal under 20 rows lost the running command with the panel's now section:\n%s", frame)
	}
	if rows := strings.Split(frame, "\n"); len(rows) > m.height {
		t.Fatalf("%d rows overflow %d with the activity line:\n%s", len(rows), m.height, frame)
	}
	// a narrow terminal is unchanged: under 20 rows it keeps its rows and draws no activity line (the todo line above
	// the composer still names the running command, which is not the activity line)
	n := chatFixture(t)
	n.width, n.height = 100, 18
	n.syncChat()
	n.chat.group.running, n.chat.group.runningSince = "make test", float64(time.Now().Unix())
	if n.sideWidth() != 0 {
		t.Fatalf("100 columns must not show the side panel (sideWidth %d)", n.sideWidth())
	}
	act := strings.TrimSpace(ansi.Strip(n.activityLine(max(18, n.width-2))))
	if act == "" {
		t.Fatal("the fixture has no activity line to test the narrow gate with")
	}
	if frame := ansi.Strip(n.render()); strings.Contains(frame, act) {
		t.Fatalf("a narrow small terminal drew the activity line it keeps its rows from (%q):\n%s", act, frame)
	}
}

func TestNotificationsOncePerItemAndNotForWhatWasAlreadyThere(t *testing.T) {
	var got []string
	old := notifyRun
	notifyRun = func(u, title, body string) { got = append(got, u+"|"+title+"|"+body) }
	defer func() { notifyRun = old }()
	m := chatFixture(t)
	m.reqs = []emberReq{{ID: "old", Kind: "question", Text: "already pending"}}
	m.notifyRequests()
	if len(got) != 0 {
		t.Fatalf("what is pending at start is not announced: %v", got)
	}
	m.reqs = append(m.reqs, emberReq{ID: "new", Cmd: "apt-get install jq"})
	m.notifyRequests()
	m.notifyRequests()
	if len(got) != 1 || !strings.Contains(got[0], "critical|Ember: root approval needed|apt-get install jq") {
		t.Fatalf("one notification for the new root request: %v", got)
	}
	m.notifyResident(nil) // first pass: silent
	m.resident.Goals = append(m.resident.Goals, residentGoal{ID: "g2", State: "completed", Summary: "Report written."})
	m.notifyResident([]residentEvent{{Seq: 99, Kind: "report", Data: map[string]any{"level": "need_you", "text": "the disk is full"}}})
	joined := strings.Join(got, "\n")
	if !strings.Contains(joined, "needs you|the disk is full") || !strings.Contains(joined, "goal done|Report written.") {
		t.Fatalf("need_you and a finished goal are announced: %v", got)
	}
}

func TestComposerExtras(t *testing.T) {
	m := chatFixture(t)
	// Ctrl+R: earlier prompts containing the draft, newest first
	m.residentEvents = append(m.residentEvents,
		residentEvent{Seq: 900, Kind: "goal_queued", Data: map[string]any{"prompt": "fix the parser tests"}},
		residentEvent{Seq: 901, Kind: "user_message", Data: map[string]any{"text": "also run the parser benchmark"}})
	m.chat.compose.SetValue("parser")
	next, _, ok := m.composerKey(tea.KeyPressMsg{Code: 'r', Mod: tea.ModCtrl})
	if !ok || next.chat.compose.Value() != "also run the parser benchmark" {
		t.Fatalf("Ctrl+R gives the newest matching prompt: %q", next.chat.compose.Value())
	}
	next, _, _ = next.composerKey(tea.KeyPressMsg{Code: 'r', Mod: tea.ModCtrl})
	if next.chat.compose.Value() != "fix the parser tests" {
		t.Fatalf("a second Ctrl+R goes further back: %q", next.chat.compose.Value())
	}
	// Ctrl+X Ctrl+E opens the editor (here: true, which returns at once)
	t.Setenv("VISUAL", "true")
	n2, _, _ := m.composerKey(tea.KeyPressMsg{Code: 'x', Mod: tea.ModCtrl})
	if _, cmd, ok := n2.composerKey(tea.KeyPressMsg{Code: 'e', Mod: tea.ModCtrl}); !ok || cmd == nil {
		t.Fatal("Ctrl+X then Ctrl+E opens the editor")
	}
	if _, _, ok := m.composerKey(tea.KeyPressMsg{Code: 'e', Mod: tea.ModCtrl}); ok {
		t.Fatal("Ctrl+E alone still folds the cards (not the editor)")
	}
	// Ctrl+O: every line of the open cards
	next, _, _ = m.composerKey(tea.KeyPressMsg{Code: 'o', Mod: tea.ModCtrl})
	if !next.chat.full {
		t.Fatal("Ctrl+O shows every line")
	}
	// custom commands: a markdown file, $ARGUMENTS replaced, offered by autocomplete
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	_ = os.MkdirAll(filepath.Join(dir, "caminus", "commands"), 0o755)
	_ = os.WriteFile(filepath.Join(dir, "caminus", "commands", "review.md"), []byte("---\ndescription: review\n---\nReview $ARGUMENTS for bugs."), 0o644)
	_ = os.WriteFile(filepath.Join(dir, "caminus", "commands", "goals.md"), []byte("shadowing a built-in is ignored"), 0o644)
	if got := customNames(); fmt.Sprint(got) != "[/review]" {
		t.Fatalf("custom commands: %v", got)
	}
	if got := slashMatches("/rev"); fmt.Sprint(got) != "[/review]" {
		t.Fatalf("autocomplete offers the custom command: %v", got)
	}
	if body, _ := expandCustom(customCommands()["/review"], "panel/shell.go"); body != "Review panel/shell.go for bugs." {
		t.Fatalf("expanded: %q", body)
	}
}

func TestSteeringViews(t *testing.T) {
	m := chatFixture(t)
	// /diff opens a coloured view
	m.chat.view = textView{open: true, title: "DIFF", colourDiff: true, lines: []string{"### /work/repo", "+added line", "-removed line", "@@ -1 +1 @@"}}
	view := ansi.Strip(m.renderChat())
	for _, want := range []string{"diff", "+added line", "-removed line"} {
		if !strings.Contains(view, want) {
			t.Fatalf("diff view misses %q:\n%s", want, view)
		}
	}
	next, _ := m.textKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	m = next.(emberModel)
	if m.chat.view.open {
		t.Fatal("Esc closes the view")
	}
	// /rewind takes two presses
	m.chat.rewind = rewindState{open: true, goal: "goal1234abcd", steps: []rewindStep{{Step: 2, Label: "edit a.py"}, {Step: 5, Label: "write b.py"}}, sel: 1}
	if v := ansi.Strip(m.renderChat()); !strings.Contains(v, "undo from step 5 on  (write b.py)") || !strings.Contains(v, "side effects are not undone") {
		t.Fatalf("rewind picker:\n%s", v)
	}
	next, cmd := m.rewindKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	m = next.(emberModel)
	if cmd != nil || !strings.Contains(m.msg, "press Enter again") {
		t.Fatalf("the first Enter only arms it: %q", m.msg)
	}
	next, cmd = m.rewindKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	if cmd == nil || next.(emberModel).chat.rewind.open {
		t.Fatal("the second Enter rewinds and closes")
	}
	// a waiting plan is a card above the composer
	m = chatFixture(t)
	m.resident.Goals = append(m.resident.Goals, residentGoal{ID: "plan5678abcd", State: "waiting_plan", PlanText: "1. read the parser\n2. add the tests"})
	if v := ansi.Strip(m.renderChat()); !strings.Contains(v, "PLAN · goal") || !strings.Contains(v, "2. add the tests") || !strings.Contains(v, "/plan approve") {
		t.Fatalf("plan card:\n%s", v)
	}
	if _, cmd, ok := m.steerSlash("/plan", "approve"); !ok || cmd == nil {
		t.Fatal("/plan approve decides the waiting plan")
	}
	// ↑ on an empty composer pulls back; Esc while a reply streams interrupts
	m.chat.compose.SetValue("")
	m.chat.newGoal = false
	m.chat.target = "plan5678abcd"
	if _, cmd := m.chatDraftKey(tea.KeyPressMsg{Code: tea.KeyUp}); cmd == nil {
		t.Fatal("↑ on an empty composer asks to pull back the last message")
	}
	text := "edited again"
	next, _ = m.Update(unsendMsg{text: &text})
	if next.(emberModel).chat.compose.Value() != "edited again" {
		t.Fatal("the pulled-back message is in the composer")
	}
	m.chat.live.active = true
	if _, cmd := m.chatDraftKey(tea.KeyPressMsg{Code: tea.KeyEscape}); cmd == nil {
		t.Fatal("Esc while a reply is written interrupts the turn")
	}
}

func TestTheLiveReplyHasTheWholeWidth(t *testing.T) {
	old := g
	defer func() { g = old }()
	g = glyphTiers["unicode"]
	m := chatFixture(t)
	m.chat.live = residentLive{active: true, turn: "t1", text: "writing the report now"}
	a := m.liveBlock(100)
	// Ember is drawn only on a new goal's welcome screen now (the user's call): the live text has the whole width
	if strings.Contains(ansi.Strip(a), "▀") || !strings.Contains(ansi.Strip(a), "writing the report now") {
		t.Fatalf("the live text, no Ember beside it:\n%s", ansi.Strip(a))
	}
	if n := m.liveBlock(40); strings.Contains(ansi.Strip(n), "▀") {
		t.Fatalf("a narrow box leaves Ember out:\n%s", ansi.Strip(n))
	}
}

func TestTheBoundedHistoryTrimKeepsTheDrawnPosition(t *testing.T) {
	m := chatFixture(t)
	evs := make([]residentEvent, 0, maxResidentEvents)
	for i := 1; i < maxResidentEvents; i++ { // one short of the bound: all of it is drawn
		evs = append(evs, residentEvent{Seq: 10000 + i, Kind: "note", Data: map[string]any{}})
	}
	m.receiveResident(residentMsg{agent: m.agentName, status: m.resident, events: evs})
	if m.chat.rendered != len(m.residentEvents) {
		t.Fatalf("everything drawn: %d of %d", m.chat.rendered, len(m.residentEvents))
	}
	// crossing the bound trims the oldest half; drawing must not slice past the end (it panicked)
	m.receiveResident(residentMsg{agent: m.agentName, status: m.resident, events: []residentEvent{
		{Seq: 10000 + maxResidentEvents, Kind: "note", Data: map[string]any{}},
		{Seq: 10000 + maxResidentEvents + 1, Kind: "note", Data: map[string]any{}}}})
	if m.chat.rendered != len(m.residentEvents) || len(m.residentEvents) > maxResidentEvents {
		t.Fatalf("after the trim: rendered %d, events %d", m.chat.rendered, len(m.residentEvents))
	}
}

func TestCompactTranscriptDrawsACardPerAction(t *testing.T) {
	m := chatFixture(t)
	m.chat.cards, m.chat.content, m.chat.rendered = false, "", 0
	call := func(id, name, args string) map[string]any {
		return map[string]any{"id": id, "type": "function", "function": map[string]any{"name": name, "arguments": args}}
	}
	res := func(seq int, id, name string, r map[string]any) residentEvent {
		return residentEvent{Seq: seq, Kind: "tool_result", Data: map[string]any{"name": name, "call_id": id, "result": r}}
	}
	m.residentEvents = append(m.residentEvents,
		residentEvent{Seq: 500, Kind: "assistant", Data: map[string]any{"content": "Checking the CVEs now.", "reasoning": "long thoughts",
			"tool_calls": []any{call("c1", "terminal", `{"command":"ls cve/"}`), call("c2", "read", `{"path":"a.md"}`),
				call("c3", "web_search", `{"query":"CVE-2026-1 patch"}`), call("c4", "remember", `{"name":"cve-list","summary":"two CVEs open","text":"x"}`)}}},
		res(501, "c1", "terminal", map[string]any{"running": false, "exit_code": float64(0), "output": "a\nb\nc\nd"}),
		res(502, "c2", "read", map[string]any{"path": "a.md", "shown": "1-40"}),
		res(503, "c3", "web_search", map[string]any{"engine": "bing", "results": []any{
			map[string]any{"title": "Fix for CVE-2026-1", "href": "https://www.example.org/a"}}}),
		res(504, "c4", "remember", map[string]any{"ok": true}),
		residentEvent{Seq: 505, Kind: "gate", Data: map[string]any{"command": "test -s PRIVILEGED-STAGE1.md && grep -q Step1", "passed": false}},
		residentEvent{Seq: 506, Kind: "assistant", Data: map[string]any{"tool_calls": []any{call("c5", "terminal", `{"command":"jq . n.json"}`),
			call("c6", "remember", `{"action":"tidy","index":"- [a](notes/a.md) — x"}`),
			call("c7", "remember", `{"action":"tidy","index":"- [b](notes/b.md) — y"}`)}}},
		res(507, "c5", "terminal", map[string]any{"error": "boom"}),
		res(508, "c6", "remember", map[string]any{"index_bytes": float64(2100), "was_bytes": float64(3500)}),
		res(509, "c7", "remember", map[string]any{"error": "tidy refused, MEMORY.md is unchanged: notes/a.md would be reachable from nowhere"}),
	)
	m.syncChat()
	v := ansi.Strip(m.chat.content)
	if !strings.Contains(v, "● Checking the CVEs now.") || strings.Contains(v, "agent\n") {
		t.Fatalf("the agent's words stay whole:\n%s", v)
	}
	for _, want := range []string{"terminal  $ ls cve/  ·  exit 0 · 4 lines", "d", "read  a.md  ·  lines 1-40",
		"web_search  “CVE-2026-1 patch”  ·  1 results · bing", "Fix for CVE-2026-1  example.org",
		"remember  cve-list  ·  two CVEs open", "terminal  $ jq . n.json  ·  boom", "remember  tidy MEMORY.md  ·  3500 → 2100 bytes",
		"remember  tidy MEMORY…  ·  tidy refused, MEMORY.md is unchanged"} {
		if !strings.Contains(v, want) {
			t.Fatalf("every action is a card (missing %q):\n%s", want, v)
		}
	}
	if n := strings.Count(v, g.working+" "); n < 5 {
		t.Fatalf("five calls, five cards: %d\n%s", n, v)
	}
	if strings.Contains(v, "PRIVILEGED-STAGE1") || strings.Contains(v, "thinking ·") {
		t.Fatalf("compact still hides gate commands and the thinking:\n%s", v)
	}
	if !strings.Contains(ansi.Strip(m.chat.transcript.View()), "gate fails") {
		t.Fatal("the latest gate run shows under the cards")
	}
	m = m.toggleLayout()
	if v := ansi.Strip(m.chat.content); !strings.Contains(v, "PRIVILEGED-STAGE1") || !strings.Contains(v, "long thoughts") {
		t.Fatalf("Ctrl+O shows everything:\n%s", v)
	}
}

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

func TestARecoveredCutOffIsANoteNotAnError(t *testing.T) {
	m := chatFixture(t)
	m.chat.cards, m.chat.renderWidth = false, 140
	block := ansi.Strip(m.chat.eventBlock(residentEvent{Seq: 700, Kind: "model_truncated", Data: map[string]any{
		"error": "model output budget exhausted; increase --max-tokens and resume this goal", "recovered": true, "streak": 1.0}}))
	if strings.Contains(block, "error") || strings.Contains(block, "--max-tokens") || !strings.Contains(block, "retries in smaller pieces (1 of 3") {
		t.Fatalf("a handled cut-off is a quiet note:\n%s", block)
	}
}

func TestAWideTerminalStreamsTheReasoningsLastLinesUntilTheText(t *testing.T) {
	old := g
	defer func() { g = old }()
	g = glyphTiers["unicode"]
	m := chatFixture(t)
	m.width, m.height = 200, 40
	tw := m.transcriptWidth(m.width)
	var reasoning []string
	for i := 1; i <= 9; i++ {
		reasoning = append(reasoning, fmt.Sprintf("step %d of the plan", i))
	}
	long := "and a last thought long enough to wrap: " + strings.Repeat("word ", 40)
	m.chat.live = residentLive{active: true, turn: "t1", reasoning: strings.Join(reasoning, "\n") + "\n" + long + "\n"}
	m.syncChat()
	block := m.liveInline(tw)
	plain := strings.Split(ansi.Strip(block), "\n")
	// the heading, then at most four dimmed gutter rows, the cursor at the end
	if !strings.Contains(plain[0], "thinking") || len(plain) != 1+liveGistRows || !strings.HasSuffix(plain[len(plain)-1], "▌") {
		t.Fatalf("the heading and the reasoning's last four rows:\n%s", ansi.Strip(block))
	}
	for _, r := range plain[1:] {
		if !strings.HasPrefix(r, "  │ ") || ansi.StringWidth(r) > tw {
			t.Fatalf("a dimmed gutter row inside the transcript's width (%d): %q", tw, r)
		}
	}
	if !strings.Contains(block, emberDim.Render("│ step 9 of the plan")) || strings.Contains(block, "step 8") {
		t.Fatalf("the last lines, dimmed (the wrapped thought takes the rest):\n%s", ansi.Strip(block))
	}
	if !strings.Contains(ansi.Strip(m.chat.transcript.View()), "step 9 of the plan") {
		t.Fatal("the transcript shows them")
	}
	// a frame tick between updates leaves the block as it was (no transcript reset per frame)
	m.tickN++
	if again := m.liveInline(tw); again != block {
		t.Fatalf("the block moved with the clock:\n%q\n%q", block, again)
	}
	// a tool call written with no reasoning says which tool is being prepared
	m.chat.live = residentLive{active: true, turn: "t2", tools: []string{"terminal"}}
	if b := ansi.Strip(m.liveInline(tw)); !strings.Contains(b, "preparing terminal▌") {
		t.Fatalf("preparing the tool:\n%s", b)
	}
	// the reply text replaces the reasoning
	m.chat.live = residentLive{active: true, turn: "t1", reasoning: strings.Join(reasoning, "\n"), text: "Here is the plan."}
	m.syncChat()
	if b := ansi.Strip(m.liveInline(tw)); !strings.Contains(b, "Here is the plan.▌") || strings.Contains(b, "step 9") || strings.Contains(b, "│") {
		t.Fatalf("the text replaces the reasoning:\n%s", b)
	}
	// the landed turn folds the reasoning into the collapsed thinking line, as before
	m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{{Seq: 50, Goal: "original", Kind: "assistant",
		Data: map[string]any{"content": "Here is the plan.", "reasoning": strings.Join(reasoning, "\n")}}}})
	m.syncChat()
	view := ansi.Strip(m.chat.transcript.View())
	if m.liveInline(tw) != "" || !strings.Contains(view, "thinking · 9 lines") || strings.Contains(view, "step 9") || strings.Contains(view, "▌") {
		t.Fatalf("landed, the reasoning folds:\n%s", view)
	}
}

func TestAWideTerminalPutsTasksAtTheTopRight(t *testing.T) {
	old := g
	defer func() { g = old }()
	g = glyphTiers["unicode"]
	m := chatFixture(t)
	m.width, m.height = 220, 50
	m.residentEvents = append(m.residentEvents,
		residentEvent{Seq: 900, Goal: "original", Kind: "assistant", Data: map[string]any{"content": "Checking the CVEs.", "reasoning": "first the NVD feed"}},
		residentEvent{Seq: 901, Goal: "original", Kind: "todo", Data: map[string]any{"items": []any{
			map[string]any{"text": "probe the API", "state": "done"}, map[string]any{"text": "write the CLI", "state": "in_progress"},
			map[string]any{"text": "the web UI", "state": "pending"}}}})
	m.residentEvents = append(m.residentEvents, residentEvent{Seq: 902, Goal: "original", Kind: "assistant",
		Data: map[string]any{"reasoning": "a\ttabbed\tthought"}})
	m.syncChat()
	m.chat.group.running, m.chat.group.runningSince = "make test", float64(time.Now().Unix())
	fits := func(frame string) []string {
		t.Helper()
		rows := strings.Split(frame, "\n")
		if len(rows) > m.height {
			t.Fatalf("%d rows overflow %d", len(rows), m.height)
		}
		for _, r := range rows {
			if ansi.StringWidth(r) > m.width {
				t.Fatalf("row too wide (%d): %q", ansi.StringWidth(r), r)
			}
		}
		return rows
	}
	side := func(row string) string { return ansi.Cut(row, m.transcriptWidth(max(20, m.width)), m.width) } // the right column's cells
	frame := ansi.Strip(m.render())
	rows := fits(frame)
	for _, want := range []string{"tasks  1 of 3 done", "◐ write the CLI", "make test", "Checking the CVEs."} {
		if !strings.Contains(frame, want) {
			t.Fatalf("missing %q:\n%s", want, frame)
		}
	}
	// the tasks sit at the top right, on the transcript's first row; no thoughts box stays up there or anywhere
	top := lipgloss.Height(m.chatHead(m.width))
	if s := side(rows[top]); !strings.Contains(s, "tasks  1 of 3 done") {
		t.Fatalf("the first row of the right column is the tasks heading, got %q:\n%s", s, frame)
	}
	// (#334) tasks only: the live state lives in the activity line above the composer, so no "now" section sits
	// under the tasks (it showed "between steps" while the activity line had the turn running)
	for i := top; i < len(rows); i++ {
		if s := strings.TrimSpace(side(rows[i])); strings.HasPrefix(s, "now ") {
			t.Fatalf("the side panel carries a now section again (row %d): %q", i, s)
		}
	}
	if strings.Contains(frame, "thoughts") || strings.Contains(frame, "first the NVD feed") || strings.Contains(frame, "tabbed") {
		t.Fatalf("no thoughts box on a wide terminal:\n%s", frame)
	}
	if n := strings.Count(frame, "write the CLI"); n != 1 {
		t.Fatalf("the tasks show once, not %d times:\n%s", n, frame)
	}
	if strings.Contains(frame, "Task 2 of 3") {
		t.Fatal("the line above the composer moves into the side panel")
	}
	// a reply being written streams into the transcript as its last block, like a chat: no box under it, nothing across
	// both columns, the right column at its full height (at 220 x 50 and at the smallest wide size)
	for _, sz := range [][2]int{{220, 50}, {160, 24}} {
		m.width, m.height = sz[0], sz[1]
		m.chat.live = residentLive{}
		m.syncChat()
		idle := m.chat.transcript.Height()
		m.chat.live = residentLive{active: true, turn: "t1", reasoning: "weighing the flags", text: "Writing the CLI now.", tools: []string{"terminal"}}
		m.syncChat()
		live := ansi.Strip(m.render())
		rows = fits(live)
		top, tw, h := lipgloss.Height(m.chatHead(m.width)), m.transcriptWidth(max(20, m.width)), m.chat.transcript.Height()
		if h != idle || m.liveBlock(m.width) != "" {
			t.Fatalf("%v: no box under the transcript (its height %d, %d idle):\n%s", sz, h, idle, live)
		}
		at := -1
		for i := top; i < top+h; i++ {
			if gap := ansi.Cut(rows[i], tw, tw+1); gap != " " && gap != "" {
				t.Fatalf("%v: row %d runs across both columns: %q", sz, i, rows[i])
			}
			if strings.Contains(ansi.Cut(rows[i], 0, tw), "Writing the CLI now.▌") {
				at = i
			}
		}
		if at < 0 || !strings.Contains(live, "agent") || !strings.Contains(live, "terminal …") || strings.Contains(live, "weighing the flags") {
			t.Fatalf("%v: the reply streams in the transcript (heading, tools, text and cursor; its reasoning folded):\n%s", sz, live)
		}
		if s := side(rows[top]); !strings.Contains(s, "tasks  1 of 3 done") || strings.Count(live, "write the CLI") != 1 {
			t.Fatalf("%v: the tasks stay at the top right, once:\n%s", sz, live)
		}
		// a tick between live updates leaves the streamed block as it was: a change there resets the whole transcript
		// on every frame (BenchmarkResidentLiveWide frame)
		before := m.liveInline(tw)
		m.tickN++
		if after := m.liveInline(tw); after != before {
			t.Fatalf("%v: the streamed block moves with the clock:\n%q\n%q", sz, before, after)
		}
	}
	// the transcript stays pinned to the bottom while text streams, unless the reader scrolled up
	for i := 0; i < 40; i++ {
		m.residentEvents = append(m.residentEvents, residentEvent{Seq: 1000 + i, Goal: "original", Kind: "user_message", Data: map[string]any{"text": fmt.Sprintf("note %d", i)}})
	}
	m.syncChat()
	m.chat.transcript.GotoBottom()
	next, _ := m.Update(residentLiveMsg{turn: "t1", text: " More."})
	m = next.(emberModel)
	if !m.chat.transcript.AtBottom() || !strings.Contains(ansi.Strip(m.chat.transcript.View()), "More.▌") {
		t.Fatalf("pinned to the newest text:\n%s", ansi.Strip(m.chat.transcript.View()))
	}
	m.chat.transcript.ScrollUp(10)
	off := m.chat.transcript.YOffset()
	next, _ = m.Update(residentLiveMsg{turn: "t1", text: " Again."})
	m = next.(emberModel)
	if m.chat.transcript.YOffset() != off || !strings.Contains(m.chat.liveShown, "Again.") {
		t.Fatalf("scrolled up, the view stays (offset %d, was %d)", m.chat.transcript.YOffset(), off)
	}
	m.width, m.height = 220, 50
	m.chat.live = residentLive{}
	m.syncChat()
	m.resident.Goals[0].State = "completed"
	if f := ansi.Strip(m.render()); strings.Contains(f, "make test") {
		t.Fatal("a command of a goal that ended is not running now")
	}
	m.resident.Goals[0].State = "working"
	m.width = 120
	if f := ansi.Strip(m.render()); strings.Contains(f, "Tasks  1 of 3") || !strings.Contains(f, "Task 2 of 3") {
		t.Fatalf("a narrow terminal keeps the line above the composer:\n%s", f)
	}
}

func TestEmbersEmptyNoteWrapsBesideEmber(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 50
	box := ansi.Strip(m.liveBlock(70))
	for _, row := range strings.Split(box, "\n") {
		if ansi.StringWidth(row) > 70 {
			t.Fatalf("row wider than the box: %q", row)
		}
	}
	if !strings.Contains(box, "no thoughts yet") {
		t.Fatalf("the empty note:\n%s", box)
	}
}

func TestDragOverTheHistorySelectsAndCopiesItsText(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 30
	m.chat.cards = false
	m.residentEvents = append(m.residentEvents,
		residentEvent{Seq: 950, Goal: "original", Kind: "assistant", Data: map[string]any{"content": "First reply about the kernel."}},
		residentEvent{Seq: 951, Goal: "original", Kind: "assistant", Data: map[string]any{"content": "Second reply with a path /etc/hosts."}})
	m.syncChat()
	m.chat.transcript.GotoTop()
	lines := strings.Split(ansi.Strip(m.chat.transcript.GetContent()), "\n")
	first, second := -1, -1
	for i, ln := range lines {
		if strings.Contains(ln, "First reply") {
			first = i
		}
		if strings.Contains(ln, "Second reply") {
			second = i
		}
	}
	if first < 0 || second < 0 {
		t.Fatalf("fixture: replies not in the transcript:\n%s", strings.Join(lines, "\n"))
	}
	top := lipgloss.Height(m.chatHead(m.width))
	y := func(line int) int { return top + line - m.chat.transcript.YOffset() }
	cell := func(line, word string) int { return ansi.StringWidth(line[:strings.Index(line, word)]) } // cells, not bytes
	x1 := cell(lines[first], "First")
	x2 := cell(lines[second], "hosts") + len("hosts") - 1
	next, _ := m.chatUpdate(tea.MouseClickMsg{X: x1, Y: y(first), Button: tea.MouseLeft})
	m = next.(emberModel)
	next, _ = m.chatUpdate(tea.MouseMotionMsg{X: x2, Y: y(second), Button: tea.MouseLeft})
	m = next.(emberModel)
	if !strings.Contains(m.render(), "\x1b[7m") {
		t.Fatal("the drag is highlighted while it goes on")
	}
	next, cmd := m.chatUpdate(tea.MouseReleaseMsg{X: x2, Y: y(second), Button: tea.MouseLeft})
	m = next.(emberModel)
	got := m.selectedText()
	if !strings.HasPrefix(got, "First reply about the kernel.") || !strings.HasSuffix(got, "Second reply with a path /etc/hosts") {
		t.Fatalf("selected text:\n%q", got)
	}
	if cmd == nil || !strings.Contains(m.msg, "copied") {
		t.Fatalf("the release copies (msg %q)", m.msg)
	}
	next, _ = m.chatUpdate(tea.MouseClickMsg{X: x1, Y: y(first), Button: tea.MouseLeft})
	m = next.(emberModel)
	next, _ = m.chatUpdate(tea.MouseReleaseMsg{X: x1, Y: y(first), Button: tea.MouseLeft})
	m = next.(emberModel)
	if m.chat.sel.shown || m.chat.sel.dragging {
		t.Fatal("a click without a drag clears the selection")
	}
}

// dragOver drags the mouse through the program's Update from the first cell of from to the last cell of to (each the
// first row of the drawn screen that holds it) and returns the model after the release and the text it copied (what
// the release's OSC 52 command carries; the desktop tool's command beside it is never run).
func dragOver(t *testing.T, m emberModel, from, to string) (emberModel, string) {
	t.Helper()
	at := func(s string, last bool) (int, int) {
		for y, row := range strings.Split(ansi.Strip(m.render()), "\n") {
			if i := strings.Index(row, s); i >= 0 {
				x := ansi.StringWidth(row[:i])
				if last {
					x += ansi.StringWidth(s) - 1
				}
				return x, y
			}
		}
		t.Fatalf("%q is not on the screen:\n%s", s, ansi.Strip(m.render()))
		return 0, 0
	}
	x1, y1 := at(from, false)
	x2, y2 := at(to, true)
	for _, msg := range []tea.Msg{tea.MouseClickMsg{X: x1, Y: y1, Button: tea.MouseLeft},
		tea.MouseMotionMsg{X: x2, Y: y2, Button: tea.MouseLeft}} {
		next, _ := m.Update(msg)
		m = next.(emberModel)
	}
	if !strings.Contains(m.render(), "\x1b[7m") {
		t.Fatal("the drag is highlighted while it goes on")
	}
	next, cmd := m.Update(tea.MouseReleaseMsg{X: x2, Y: y2, Button: tea.MouseLeft})
	m = next.(emberModel)
	var batch tea.BatchMsg
	if cmd != nil {
		batch, _ = cmd().(tea.BatchMsg)
	}
	if len(batch) == 0 || !strings.Contains(m.msg, "copied") {
		t.Fatalf("the release copies (msg %q)", m.msg)
	}
	return m, fmt.Sprint(batch[0]())
}

func TestDragSelectsAndCopiesInEveryAreaOfTheScreen(t *testing.T) {
	cases := []struct {
		name, from, to string
		open           func(*emberModel)
		want           string
		has, not       []string
	}{
		{name: "chat", from: "total_value starts", to: "never counts.",
			want: "total_value starts at items[1:], so the first row never counts."},
		{name: "folded card", from: "● terminal", to: "FAILED (failures=1)",
			want: "● terminal  $ python3 -m unittest -q  ·  exit 1 · 7 lines\n  ⎿ Ran 4 tests in 0.002s\n\n    FAILED (failures=1)"},
		{name: "unfolded card", from: "▾ ± edit", to: "price in items:",
			want: "▾ ± edit  inventory.py  ·  +1 −1\n   │   16 -     for name, qty, price in items[1:]:\n   │   16 +     for name, qty, price in items:"},
		{name: "side pane", from: "tasks  3 of 4", to: "◐ run the tests",
			want: "tasks  3 of 4 done\n ● read inventory.py\n ● state the done check\n ● fix total_value\n ◐ run the tests",
			not:  []string{"FAILED", "test_stock", "edit"}},
		{name: "header", from: "EMBER", to: "● working", want: "EMBER · resident ● working"},
		{name: "status line", from: "◈ swift-1.5", to: "42 tok/s", want: "◈ swift-1.5 · 9K/32K ▓▓░░░░░░ · ⇢ read 771 · write 42 tok/s"},
		{name: "typing box", from: "╭─ to goal", to: "! for shell mode",
			want: "to goal g1\n› message the agent · Enter nudges · /steer redirects · ! for shell mode"},
		{name: "dialog", from: "goals  1 open", to: "n new goal", open: func(m *emberModel) { m.chat.goals = true },
			not: []string{"│", "╭", "─"}},
		{name: "session picker", from: "no goal yet", to: "Esc back", open: func(m *emberModel) { m.chat.picker = true },
			has: []string{"+ new session", "no GitHub account\n$0.00 today in this session", "Esc back"}, not: []string{"│", "╭", "╮", "╯", "╰"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m := shotEmber(t, shotWidth, shotHeight) // wide enough for the side pane
			if c.open != nil {
				c.open(&m)
			}
			m, got := dragOver(t, m, c.from, c.to)
			if c.want != "" && got != c.want {
				t.Fatalf("copied:\n%q\nwant:\n%q", got, c.want)
			}
			if !strings.HasPrefix(got, strings.TrimLeft(c.from, "╭─ ")) {
				t.Fatalf("the copy starts where the drag did: %q", got)
			}
			for _, part := range c.has {
				if !strings.Contains(got, part) {
					t.Fatalf("the copy lost %q:\n%s", part, got)
				}
			}
			for _, bad := range c.not {
				if strings.Contains(got, bad) {
					t.Fatalf("the copy took %q from outside its area or a frame:\n%s", bad, got)
				}
			}
			t.Logf("copied from the %s:\n%s", c.name, got)
			next, _ := m.Update(tea.MouseClickMsg{X: 1, Y: 1, Button: tea.MouseLeft})
			next, _ = next.(emberModel).Update(tea.MouseReleaseMsg{X: 1, Y: 1, Button: tea.MouseLeft})
			if m = next.(emberModel); strings.Contains(m.render(), "\x1b[7m") {
				t.Fatal("a click clears the selection")
			}
		})
	}
}

func TestASelectionShowsOnlyWhereItsTextIs(t *testing.T) {
	m := shotEmber(t, shotWidth, shotHeight)
	m, _ = dragOver(t, m, "total_value starts", "never counts.")
	m.chat.goals = true
	if strings.Contains(m.render(), "\x1b[7m") {
		t.Fatal("a dialog over the history hides the history's selection; it is not drawn over the dialog")
	}
	m.chat.goals = false
	m, _ = dragOver(t, m, "╭─ to goal", "! for shell mode")
	lit := strings.Split(m.render(), "\x1b[7m")[1:]
	if len(lit) != 2 {
		t.Fatalf("both selected rows show (%d)", len(lit))
	}
	for _, seg := range lit {
		if seg = seg[:strings.Index(seg, "\x1b[")]; strings.ContainsAny(seg, "╭╮│") {
			t.Fatalf("the composer's border is not highlighted (it is not copied): %q", seg)
		}
	}
	next, _ := m.Update(tea.KeyPressMsg{Code: tea.KeyDown})
	if strings.Contains(next.(emberModel).render(), "\x1b[7m") {
		t.Fatal("a key clears a selection over the frame")
	}
}

// twoFoldedCards is the shot's session with its second test run finished: two terminal cards that each show only
// their last 3 output lines.
func twoFoldedCards(t *testing.T, h int) emberModel {
	m := shotEmber(t, shotWidth, h)
	m.chat.live = residentLive{}
	m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{{Seq: 19, Goal: "g1",
		Kind: "tool_result", Data: map[string]any{"name": "terminal", "call_id": "c5", "result": map[string]any{
			"session": "s2", "exit_code": 0.0, "output": "....\nall four pass\n\nRan 4 tests in 0.002s\n\nOK\n"}}}}})
	m.chat.transcript.GotoBottom()
	return m
}

// screenRow is the screen row (and the column) where s first shows; -1 when it is not on the screen.
func screenRow(m emberModel, s string) (int, int) {
	for y, row := range strings.Split(ansi.Strip(m.render()), "\n") {
		if i := strings.Index(row, s); i >= 0 {
			return y, ansi.StringWidth(row[:i])
		}
	}
	return -1, 0
}

func click(m emberModel, x, y int) (emberModel, tea.Cmd) {
	next, _ := m.Update(tea.MouseClickMsg{X: x, Y: y, Button: tea.MouseLeft})
	next, cmd := next.(emberModel).Update(tea.MouseReleaseMsg{X: x, Y: y, Button: tea.MouseLeft})
	return next.(emberModel), cmd
}

func TestAClickOpensOnlyTheCardUnderIt(t *testing.T) {
	for _, place := range []string{"at the bottom", "scrolled up"} {
		t.Run(place, func(t *testing.T) {
			m := twoFoldedCards(t, 30) // (short: the history is taller than its window)
			if place == "scrolled up" {
				m.chat.transcript.GotoTop()
			}
			head := "exit 1 · 7 lines" // the first run's card; its first 4 output lines are folded away
			y, x := screenRow(m, head)
			tr := m.chat.transcript
			if y < 0 || !strings.Contains(ansi.Strip(m.chat.content), "exit 0 · 6 lines") || tr.TotalLineCount() <= tr.Height() ||
				tr.AtBottom() != (place == "at the bottom") {
				t.Fatalf("fixture: both cards, a history taller than its window, the card on the screen:\n%s", ansi.Strip(m.render()))
			}
			for _, hidden := range []string{"FAIL: test_total", "all four pass"} {
				if strings.Contains(ansi.Strip(m.chat.content), hidden) {
					t.Fatalf("fixture: %q is folded away", hidden)
				}
			}
			before := ansi.Strip(m.render())
			m, cmd := click(m, x, y)
			screen := ansi.Strip(m.render())
			if !strings.Contains(screen, "FAIL: test_total") || m.chat.expanded || m.chat.cards || cmd != nil {
				t.Fatalf("a click opens the card under it, in the compact view:\n%s", screen)
			}
			if strings.Contains(m.chat.content, "all four pass") || len(m.chat.opened) != 1 {
				t.Fatalf("only that card opens, not the second (opened %v)", m.chat.opened)
			}
			if y2, _ := screenRow(m, head); y2 != y {
				t.Fatalf("the card stays under the pointer: row %d, was %d", y2, y)
			}
			t.Logf("before the click:\n%s\nafter it:\n%s", before, screen)
			m, _ = click(m, x, y)
			if strings.Contains(ansi.Strip(m.render()), "FAIL: test_total") || len(m.chat.opened) != 0 {
				t.Fatal("a second click on it folds it again")
			}
			m, _ = click(m, x, y)
			next, _ := m.chatKey(tea.KeyPressMsg{Code: 'o', Mod: tea.ModCtrl})
			m = next.(emberModel)
			if !m.chat.expanded || !strings.Contains(m.chat.content, "FAIL: test_total") || !strings.Contains(m.chat.content, "all four pass") {
				t.Fatal("Ctrl+O still opens every card")
			}
			next, _ = m.chatKey(tea.KeyPressMsg{Code: 'o', Mod: tea.ModCtrl})
			if m = next.(emberModel); m.chat.expanded || strings.Contains(m.chat.content, "FAIL: test_total") {
				t.Fatal("Ctrl+O back to compact folds every card, the one a click opened too")
			}
		})
	}
}

func TestAClickOnWordsOrAShortCardDoesNothing(t *testing.T) {
	m := twoFoldedCards(t, shotHeight)
	m.chat.transcript.GotoTop()
	for _, s := range []string{"total_value starts", "inventory.py  ·  lines 14-18", "define_done"} {
		y, x := screenRow(m, s)
		if y < 0 {
			t.Fatalf("fixture: %q shows", s)
		}
		before := m.chat.content
		next, _ := click(m, x, y)
		if next.chat.content != before || len(next.chat.opened) != 0 {
			t.Fatalf("a click on %q changed the history", s)
		}
	}
}

func TestADragOverAFoldedCardSelectsWithoutOpeningIt(t *testing.T) {
	m := twoFoldedCards(t, shotHeight)
	m, got := dragOver(t, m, "● terminal  $ python3 -m unittest -q  ·  exit 1", "FAILED (failures=1)")
	if len(m.chat.opened) != 0 || m.chat.expanded || !strings.HasSuffix(got, "FAILED (failures=1)") {
		t.Fatalf("a drag over the folded card selects (%q); it does not open it", got)
	}
}

func TestAShakyClickStillClicks(t *testing.T) {
	for _, path := range []struct {
		name  string
		moves [][2]int // pointer offsets from the press, the last one where the button comes up
	}{
		{"one cell over and back", [][2]int{{1, 0}, {0, 0}}},
		{"one cell over", [][2]int{{0, 1}}},
		{"away and back where it began", [][2]int{{4, 0}, {0, 0}}},
	} {
		t.Run(path.name, func(t *testing.T) {
			m := twoFoldedCards(t, shotHeight)
			y, x := screenRow(m, "exit 1 · 7 lines")
			next, _ := m.Update(tea.MouseClickMsg{X: x, Y: y, Button: tea.MouseLeft})
			for _, d := range path.moves {
				next, _ = next.(emberModel).Update(tea.MouseMotionMsg{X: x + d[0], Y: y + d[1], Button: tea.MouseLeft})
			}
			last := path.moves[len(path.moves)-1]
			next, cmd := next.(emberModel).Update(tea.MouseReleaseMsg{X: x + last[0], Y: y + last[1], Button: tea.MouseLeft})
			if m := next.(emberModel); len(m.chat.opened) != 1 || cmd != nil || strings.Contains(m.msg, "copied") {
				t.Fatal("a press, a move of less than 2 cells (or back to the press) and a release is a click: the card opens, nothing is copied")
			}
		})
	}
}

func TestADialogsOwnBoxLinesAreCopied(t *testing.T) {
	m := shotEmber(t, shotWidth, shotHeight)
	m.chat.view = textView{open: true, title: "diff", lines: []string{"│ │ a table row │", "├── tree", "x ─── y"}}
	m, got := dragOver(t, m, "│ │ a table", "x ─── y")
	if want := "│ │ a table row │\n├── tree\nx ─── y"; got != want {
		t.Fatalf("only the dialog's own frame is left out; the │ and ─ in its content stay:\n%q\nwant\n%q", got, want)
	}
	_, got = dragOver(t, m, "diff", "x ─── y") // from the title: the box's side and the rule under the title go
	if !strings.HasPrefix(got, "diff\n") || strings.Contains(got, "────") || !strings.HasSuffix(got, "x ─── y") {
		t.Fatalf("the frame's side and the title's underline are left out:\n%s", got)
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

func TestSlashMenuMovesAndTakesTheHighlightedCommand(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 120, 40
	m.chat.compose.Focus()
	m.chat.compose.SetValue("/st")
	m.syncChat()
	if !m.slashMenuOpen() || !strings.Contains(ansi.Strip(m.render()), "run this session's loop") {
		t.Fatal("/st opens the menu with each command's description")
	}
	first, matches, _ := m.slashPick()
	next, _ := m.chatDraftKey(tea.KeyPressMsg{Code: tea.KeyDown})
	m = next.(emberModel)
	if pick, _, sel := m.slashPick(); sel != 1 || pick != matches[1] || pick == first {
		t.Fatalf("↓ moves the highlight: %q %d", pick, sel)
	}
	next, _ = m.chatDraftKey(tea.KeyPressMsg{Code: tea.KeyTab})
	m = next.(emberModel)
	if m.chat.compose.Value() != matches[1]+" " || m.slashMenuOpen() {
		t.Fatalf("Tab takes the highlighted command: %q", m.chat.compose.Value())
	}
	// Enter on a complete command runs it rather than completing it again
	m.chat.compose.SetValue("/stop")
	if _, done := m.slashMenuKey("enter"); done {
		t.Fatal("Enter on an exact command is left to submit")
	}
}

func TestUpDownRecallSentMessagesLikeAShell(t *testing.T) {
	m := chatFixture(t)
	m.chat.compose.Focus()
	for i, txt := range []string{"first message", "second message"} {
		m.receiveResident(residentMsg{agent: "resident", status: m.resident,
			events: []residentEvent{{Seq: 10 + i, Goal: "original", Kind: "user_message", Data: map[string]any{"text": txt}}}})
	}
	m.chat.newGoal, m.chat.target = true, "" // (no goal to pull a message back from: ↑ recalls at once)
	up := tea.KeyPressMsg{Code: tea.KeyUp}
	down := tea.KeyPressMsg{Code: tea.KeyDown}
	next, _ := m.chatDraftKey(up)
	m = next.(emberModel)
	if m.chat.compose.Value() != "second message" {
		t.Fatalf("↑ brings back the last sent message: %q", m.chat.compose.Value())
	}
	next, _ = m.chatDraftKey(up)
	m = next.(emberModel)
	if m.chat.compose.Value() != "first message" {
		t.Fatalf("↑ again goes further back: %q", m.chat.compose.Value())
	}
	next, _ = m.chatDraftKey(down)
	m = next.(emberModel)
	if m.chat.compose.Value() != "second message" {
		t.Fatalf("↓ comes forward: %q", m.chat.compose.Value())
	}
	next, _ = m.chatDraftKey(down)
	m = next.(emberModel)
	if m.chat.compose.Value() != "" {
		t.Fatalf("↓ past the newest leaves the draft empty: %q", m.chat.compose.Value())
	}
	// with a goal, ↑ asks the resident to pull back an unread message; "nothing waiting" recalls instead
	m.chat.newGoal, m.chat.target = false, "original"
	next, _ = m.Update(unsendMsg{})
	if next.(emberModel).chat.compose.Value() != "second message" {
		t.Fatalf("nothing to pull back: ↑ recalls: %q", next.(emberModel).chat.compose.Value())
	}
}

func TestBtwAnswerIsASectionAboveTheComposerNotAnOverlay(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 120, 40
	m.receiveResident(residentMsg{agent: "resident", status: m.resident,
		events: []residentEvent{{Seq: 2, Goal: "original", Kind: "assistant", Data: map[string]any{"content": "the transcript stays in view"}}}})
	m.chat.btw = btwState{open: true, loading: true, question: "what is left?"}
	m.syncChat()
	if v := ansi.Strip(m.render()); !strings.Contains(v, "thinking…") || !strings.Contains(v, "the transcript stays in view") {
		t.Fatalf("while it thinks: the section and the transcript both show:\n%s", v)
	}
	next, _ := m.Update(btwMsg{question: "what is left?", answer: "**Two** steps remain."})
	m = next.(emberModel)
	v := m.render()
	plain := ansi.Strip(v)
	if !strings.Contains(plain, "Two steps remain") || strings.Contains(plain, "**") || !strings.Contains(plain, "by the way") ||
		!strings.Contains(plain, "the transcript stays in view") || strings.Contains(v, `\x1b`) {
		t.Fatalf("the answer renders as Markdown in its own section, the transcript still visible:\n%s", plain)
	}
	if lines := strings.Split(plain, "\n"); len(lines) > m.height {
		t.Fatalf("%d lines overflow a %d-line terminal", len(lines), m.height)
	}
	// a popup, not more transcript: framed, its own surface colour, the title in the frame
	sec := m.btwSection(118)
	ps := ansi.Strip(sec)
	surface, _ := overlayColors()
	if !strings.Contains(ps, "╭─ by the way") || !strings.Contains(ps, "╰") || !strings.Contains(ps, "│") ||
		!strings.Contains(sec, bgSeq(surface)) || surface == themeRole("codeblock_bg") {
		t.Fatalf("the answer is a framed popup on its own surface:\n%s", ps)
	}
	for _, l := range strings.Split(ps, "\n") {
		if ansi.StringWidth(l) > 118 {
			t.Fatalf("a popup line passes its width: %q", l)
		}
	}
	for _, w := range []int{60, 80, 100, 118} { // every row as wide as the frame (a narrow terminal made the right edge ragged)
		rows := strings.Split(ansi.Strip(m.btwSection(w)), "\n")
		for _, r := range rows {
			if ansi.StringWidth(r) != ansi.StringWidth(rows[0]) || ansi.StringWidth(r) > w {
				t.Fatalf("width %d: rows %d and %d wide:\n%s", w, ansi.StringWidth(rows[0]), ansi.StringWidth(r), strings.Join(rows, "\n"))
			}
		}
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	if next.(emberModel).chat.btw.open {
		t.Fatal("Esc on an empty draft closes the section")
	}
}

func TestThemeScreenPreviewsKeepsAndRestores(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	m := chatFixture(t)
	m.width, m.height = 140, 44
	before := themeRole("accent")
	next, _ := m.chatSlash("/theme")
	m = next.(emberModel)
	if !m.chat.themes.open || len(m.chat.themes.names) < 20 {
		t.Fatalf("the screen opens with every theme (%d)", len(m.chat.themes.names))
	}
	frame := m.render()
	plain := ansi.Strip(frame)
	for _, want := range []string{"themes  ", "add tests for the parser", "the gate fails", "a framed box", "⇧Tab sessions", "↑↓ preview"} {
		if !strings.Contains(plain, want) {
			t.Fatalf("the screen misses %q:\n%s", want, plain)
		}
	}
	if len(strings.Split(plain, "\n")) > m.height || strings.Contains(frame, `\x1b`) {
		t.Fatal("the screen overflows the terminal or prints escape codes as text")
	}
	next, _ = m.themesKey(tea.KeyPressMsg{Code: tea.KeyDown})
	m = next.(emberModel)
	moved := m.chat.themes.names[m.chat.themes.sel]
	if _, err := os.Stat(themeSavePath()); err == nil {
		t.Fatal("previewing must not save")
	}
	next, _ = m.themesKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	m = next.(emberModel)
	if m.chat.themes.open || themeRole("accent") != before {
		t.Fatal("Esc closes the screen and puts the old theme back")
	}
	next, _ = m.chatSlash("/theme")
	m = next.(emberModel)
	next, _ = m.themesKey(tea.KeyPressMsg{Code: tea.KeyDown})
	m = next.(emberModel)
	next, _ = m.themesKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	if b, _ := os.ReadFile(themeSavePath()); strings.TrimSpace(string(b)) != moved {
		t.Fatalf("Enter keeps the previewed theme: saved %q, want %q", b, moved)
	}
	_ = themeLoad("caminus")
}

func TestEveryBundledThemeSetsEveryRole(t *testing.T) {
	for _, n := range themeNames() {
		data, err := themeFS.ReadFile("themes/" + n + ".theme")
		if err != nil {
			continue // a user's own file
		}
		for role := range defaultTheme() {
			if !strings.Contains(string(data), "\n"+role+" = ") {
				t.Errorf("%s does not set %s", n, role)
			}
		}
	}
}

func TestCompactingShowsUntilItEndsAndTheStatusLineCountsIt(t *testing.T) {
	old := g
	defer func() { g = old }()
	g = glyphTiers["unicode"]
	m := chatFixture(t)
	m.width, m.height = 160, 40
	m.chat.target = "original"
	m.resident.Compactions = map[string]int{"original": 2}
	m.resident.OnlineS, m.resident.DaemonAlive = 3*3600+12*60, true
	hit := 0.874
	m.resident.CacheHit = &hit
	m.receiveResident(residentMsg{agent: "resident", status: m.resident,
		events: []residentEvent{{Seq: 2, Goal: "original", Kind: "compacting", Data: map[string]any{"part": 3.0, "parts": 5.0, "before_tokens": 398000.0}}}})
	m.syncChat()
	v := ansi.Strip(m.render())
	for _, want := range []string{"⇊ compacting", "part 3 of 5", "398K", "⇊ 2 compactions", "◉ online 3h12m", "↺ 87% cached"} {
		if !strings.Contains(v, want) {
			t.Fatalf("missing %q:\n%s", want, v)
		}
	}
	if !strings.Contains(v, "▓▓░░░") {
		t.Fatalf("the parts gauge (2 of 5 done before part 3):\n%s", v)
	}
	m.receiveResident(residentMsg{agent: "resident", status: m.resident,
		events: []residentEvent{{Seq: 3, Goal: "original", Kind: "compacted", Data: map[string]any{"before": 300.0, "after": 11.0}}}})
	if v := ansi.Strip(m.render()); strings.Contains(v, "compacting ") {
		t.Fatalf("the indicator ends with the compaction:\n%s", v)
	}
	// a narrow terminal: the new bubbles go before the keys
	m.width = 80
	m.syncChat()
	if foot := ansi.Strip(m.chatFoot(80)); !strings.Contains(foot, "/help") {
		t.Fatalf("the keys stay on a narrow status line: %q", foot)
	}
}

func TestAWrittenThemeKeepsOnlyWhatValidates(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	ok := "Here you go!\n```\nname = Nord!!\n"
	for _, r := range []string{"text", "muted", "think", "dim", "accent", "ok", "warn", "action", "hot", "purple", "user", "teal", "chrome", "code_bg", "codeblock_bg"} {
		ok += r + " = #A1B2C3   (why)\n"
	}
	ok += "code_theme = rm -rf\nevil = \x1b[2J\nmain_fg = #ffffff\n```\n"
	name, file, err := themeFromAnswer(ok, "a cool nordic night")
	if err != nil {
		t.Fatal(err)
	}
	if name == "nord" || !strings.HasPrefix(name, "nord") || strings.ContainsAny(name, "! ") {
		t.Fatalf("the name is safe and never a built-in's: %q", name)
	}
	if !strings.Contains(file, "accent = #a1b2c3") || !strings.Contains(file, "code_theme = dracula") ||
		strings.Contains(file, "evil") || strings.Contains(file, "\x1b") || strings.Contains(file, "rm -rf") || strings.Contains(file, "main_fg") {
		t.Fatalf("only known roles, #rrggbb colours and a known code style survive:\n%s", file)
	}
	if roles, _ := parseTheme([]byte(file)); roles["accent"] != "#a1b2c3" {
		t.Fatalf("the file loads as a theme: %v", roles)
	}
	if _, _, err := themeFromAnswer("text = #ffffff\naccent = #00ff00", "half a theme"); err == nil || !strings.Contains(err.Error(), "missed") {
		t.Fatalf("an answer missing roles is refused: %v", err)
	}
}

func TestAMessageSitsOnTheComposerFrameAndNothingUnderTheStatusLine(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 30
	m.msg = "Delivered to goal 579e81bc"
	top := strings.Split(ansi.Strip(m.chatComposer()), "\n")[0]
	if !strings.Contains(top, "Delivered to goal 579e81bc") {
		t.Fatalf("the message rides on the composer's top border: %q", top)
	}
	if foot := m.chatFoot(100); strings.Contains(foot, "\n") || strings.Contains(ansi.Strip(foot), "Delivered") {
		t.Fatalf("no line under the status line: %q", ansi.Strip(foot))
	}
	if w := lipgloss.Width(top); w != lipgloss.Width(strings.Split(ansi.Strip(m.chatComposer()), "\n")[1]) {
		t.Fatalf("the border keeps its width: %d", w)
	}
}

func TestTheModelPillCarriesItsLabsBadge(t *testing.T) {
	for model, want := range map[string]string{"claude-haiku-5-5": "✳", "zai-glm-5-3-flash": "Z", "mistral-large-latest": "▞",
		"codestral-latest": "▞", "deepseek-ai/DeepSeek-V4.1-Flash-1017": "◆", "k3-coder": "◈", "some-other-model": ansi.Strip(g.model)} {
		if got := ansi.Strip(labBadge(model)); got != want {
			t.Fatalf("%s: badge %q, want %q", model, got, want)
		}
	}
}

func TestAStoppedDaemonShowsStoppedNotItsGoalsLastState(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 30
	m.resident.DaemonAlive = false
	if h := ansi.Strip(m.chatHead(100)); !strings.Contains(h, "stopped · /start") || strings.Contains(h, "working") {
		t.Fatalf("the header says stopped: %q", h)
	}
	if strings.Contains(m.windowTitle(), "working") {
		t.Fatalf("the tab title says stopped too: %q", m.windowTitle())
	}
}

func TestTheTabTitleIsGlyphNameStateAndEmber(t *testing.T) {
	saved := g
	defer func() { g = saved }()
	g = glyphTiers["unicode"] // (the default tier: a saved choice in the human's config is not this test's input)
	m := chatFixture(t)
	cases := []struct {
		name string
		set  func(*emberModel)
		want string
	}{
		{"loading", func(m *emberModel) { m.statusAt = time.Time{} }, "◌ resident · loading · ember"},
		{"working", func(m *emberModel) {}, "● resident · working · ember"},
		{"thinking", func(m *emberModel) { m.chat.live = residentLive{active: true} }, "● resident · thinking · ember"},
		{"writing", func(m *emberModel) { m.chat.live = residentLive{active: true, text: "a reply"} }, "● resident · writing · ember"},
		{"idle", func(m *emberModel) { m.resident.Goals = nil }, "○ resident · idle · ember"},
		{"stopped", func(m *emberModel) { m.resident.DaemonAlive = false }, "○ resident · stopped · ember"},
		{"needs you", func(m *emberModel) { m.resident.Goals = []residentGoal{{ID: "g", State: "waiting_user"}} }, "✗ resident · needs you · ember"},
	}
	for _, c := range cases {
		mm := m
		mm.resident.Goals = append([]residentGoal(nil), m.resident.Goals...)
		c.set(&mm)
		if got := ansi.Strip(mm.windowTitle()); got != c.want {
			t.Fatalf("%s: tab title %q, want %q", c.name, got, c.want)
		}
	}
}

func TestTheBadgeKeepsThePillWhole(t *testing.T) {
	saved := g
	defer func() { g = saved }()
	g = glyphTiers["nerd"]
	bar := footBar([]string{strings.TrimSpace(labBadge("claude-haiku-5-5") + " claude-haiku-5-5")}, nil, 80)
	bg := strings.TrimSuffix(strings.TrimPrefix(strings.SplitN(lipgloss.NewStyle().Background(cGray).Render("\x00"), "\x00", 2)[0], "\x1b["), "m")
	i := strings.Index(bar, "claude-haiku")
	before := bar[:i]
	last := max(strings.LastIndex(before, "\x1b[m"), strings.LastIndex(before, "\x1b[0m"))
	if last >= 0 && !strings.Contains(before[last:], bg) {
		t.Fatalf("after the badge's reset the pill's colours come back before the name: %q", before)
	}
}

func TestShellModeLikeClaudeCode(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 30
	press := func(k string) {
		var code rune
		if len(k) == 1 {
			code = rune(k[0])
		}
		msg := tea.KeyPressMsg{Code: code, Text: k}
		switch k {
		case "backspace":
			msg = tea.KeyPressMsg{Code: tea.KeyBackspace}
		case "enter":
			msg = tea.KeyPressMsg{Code: tea.KeyEnter}
		}
		next, _ := m.chatKey(msg)
		m = next.(emberModel)
	}
	press("!")
	if !m.chat.shell || m.chat.compose.Value() != "" {
		t.Fatalf("! on an empty draft enters shell mode, not the text: shell=%v %q", m.chat.shell, m.chat.compose.Value())
	}
	if box := ansi.Strip(m.chatComposer()); !strings.Contains(box, "! ") || !strings.Contains(box, "shell · runs as the agent") {
		t.Fatalf("the prompt and the border say shell mode: %q", box)
	}
	press("backspace")
	if m.chat.shell {
		t.Fatal("Backspace on an empty line leaves shell mode")
	}
	press("a")
	press("!")
	if m.chat.shell || !strings.HasSuffix(m.chat.compose.Value(), "!") {
		t.Fatalf("a ! inside a draft is text: %q", m.chat.compose.Value())
	}
}

func TestAFencedCodeBlockIsAVisiblePlate(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 40
	m.residentEvents = append(m.residentEvents, residentEvent{Seq: 9, Goal: "original", Kind: "assistant",
		Data: map[string]any{"content": "Here is the fix:\n\n```python\ndef f(n):\n    return n + 1\n```\n\nDone."}})
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	v := ansi.Strip(m.chat.content)
	for _, want := range []string{"Here is the fix:", "python", "def f(n):", "    return n + 1", "Done."} {
		if !strings.Contains(v, want) {
			t.Fatalf("missing %q:\n%s", want, v)
		}
	}
	if strings.Contains(v, "```") {
		t.Fatal("the fences themselves are not shown")
	}
	plate := bgSeq(themeRole("codeblock_bg"))
	for _, ln := range strings.Split(m.chat.content, "\n") {
		if strings.Contains(ansi.Strip(ln), "def f(n):") && !strings.Contains(ln, plate) {
			t.Fatalf("a code line sits on the code block's plate: %q", ln)
		}
	}
	segs := splitFences("a\n~~~\nx\n~~~\nb\n```go\nunclosed")
	if len(segs) != 4 || !segs[1].code || segs[1].text != "x" || !segs[3].code || segs[3].lang != "go" {
		t.Fatalf("fences: %+v", segs)
	}
}

func TestTheCompactViewShowsTheCodeAnEditWrote(t *testing.T) {
	m := chatFixture(t)
	m.height = 40
	var diff strings.Builder
	diff.WriteString("@@ -0,0 +1,20 @@")
	for i := 1; i <= 20; i++ {
		diff.WriteString(fmt.Sprintf("\n+line_%02d = %d", i, i))
	}
	m.residentEvents = []residentEvent{
		{Seq: 1, Goal: "g1", Kind: "assistant", Data: map[string]any{"content": "Writing it.", "tool_calls": []any{map[string]any{"function": map[string]any{
			"name": "write", "arguments": `{"path":"gen.py","content":"..."}`}}}}},
		{Seq: 2, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "write", "result": map[string]any{
			"path": "gen.py", "added": float64(20), "removed": float64(0), "diff": diff.String()}}},
	}
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	v := ansi.Strip(m.chat.content)
	if !strings.Contains(v, "line_01 = 1") || !strings.Contains(v, "line_08 = 8") || strings.Contains(v, "line_09 = 9") ||
		!strings.Contains(v, "12 more lines · Ctrl+O shows everything") {
		t.Fatalf("the compact view shows a long write's first 8 lines and a count:\n%s", v)
	}
}

func TestCtrlOUnfoldsAndFoldsEveryEdit(t *testing.T) {
	m := chatFixture(t)
	m.height = 40
	var diff strings.Builder
	diff.WriteString("@@ -0,0 +1,20 @@")
	for i := 1; i <= 20; i++ {
		diff.WriteString(fmt.Sprintf("\n+line_%02d = %d", i, i))
	}
	m.residentEvents = []residentEvent{{Seq: 2, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "write", "result": map[string]any{
		"path": "gen.py", "added": float64(20), "removed": float64(0), "diff": diff.String()}}}}
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	if strings.Contains(ansi.Strip(m.chat.content), "line_20 = 20") {
		t.Fatal("folded by default: the first lines only")
	}
	next, _, _ := m.composerKey(tea.KeyPressMsg{Code: 'o', Mod: tea.ModCtrl})
	m = next
	if v := ansi.Strip(m.chat.content); !strings.Contains(v, "line_20 = 20") || strings.Contains(v, "more lines") {
		t.Fatalf("Ctrl+O shows every edit in full:\n%s", v)
	}
	next, _, _ = m.composerKey(tea.KeyPressMsg{Code: 'o', Mod: tea.ModCtrl})
	if strings.Contains(ansi.Strip(next.chat.content), "line_20 = 20") {
		t.Fatal("Ctrl+O again folds them back")
	}
}

func TestAGithubCardShowsTheTextItWillPost(t *testing.T) {
	m := chatFixture(t)
	m.height = 40
	var body strings.Builder
	for i := 1; i <= 14; i++ {
		body.WriteString(fmt.Sprintf("body line %d\n", i))
	}
	h := map[string]any{"action": "comment", "repo": "a/b", "number": float64(5), "body": body.String()}
	m.width, m.height = 120, 50
	m.reqs = []emberReq{{ID: "abcdef0123456789", Kind: "github", Agent: m.agentName, Summary: "comment on a/b#5", Github: h}}
	m.chat.ready = true
	m.syncQuestion()
	v := ansi.Strip(m.questionBox())
	if !strings.Contains(v, "comment on a/b#5") || !strings.Contains(v, "body line 1") || !strings.Contains(v, "body line 10") ||
		strings.Contains(v, "body line 11") || !strings.Contains(v, "4 more lines") || !strings.Contains(v, "1. Yes") {
		t.Fatalf("the hand-off asks where you type, with the text it will post:\n%s", v)
	}
}

func TestAnEditsPlateIsOneRowPerLineWithTabsExpanded(t *testing.T) {
	diff := "@@ -455,1 +456,3 @@\n+// Update runs the message (cached per choice).\n func (m ctl) Update() {\n+\tnm, cmd := m.update(msg)"
	rows := diffLines("panel/control.go", diff, 120)
	if len(rows) != 3 {
		t.Fatalf("three diff lines, three rows (a comment's newline broke the plate): %d %q", len(rows), rows)
	}
	for _, r := range rows {
		if strings.Contains(r, "\n") || ansi.StringWidth(r) > 120 {
			t.Fatalf("one row each, within the width: %q", r)
		}
	}
	if v := ansi.Strip(rows[2]); strings.Contains(v, `\t`) || !strings.Contains(v, "+     nm, cmd") {
		t.Fatalf("a tab is spaces, not an escape: %q", v)
	}
	if w0, w1 := ansi.StringWidth(rows[0]), ansi.StringWidth(rows[2]); w0 != w1 {
		t.Fatalf("added lines' plates are one width: %d vs %d", w0, w1)
	}
}

func TestTheWheelScrollsHistoryAndAJumpPillBringsItBack(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 30
	for i := 0; i < 80; i++ {
		m.residentEvents = append(m.residentEvents, residentEvent{Seq: 1000 + i, Goal: "original", Kind: "assistant",
			Data: map[string]any{"content": fmt.Sprintf("reply %d", i)}})
	}
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	m.chat.transcript.GotoBottom()
	m.chat.live.active = true
	m.chat.live.text = strings.Repeat("thinking line\n", 50)
	next, _ := m.Update(tea.MouseWheelMsg{Button: tea.MouseWheelUp})
	m = next.(emberModel)
	if m.chat.transcript.AtBottom() {
		t.Fatal("the wheel scrolls the history even while a reply streams")
	}
	if v := ansi.Strip(m.View().Content); !strings.Contains(v, strings.TrimSpace(jumpPillText)) {
		t.Fatal("scrolled up: the jump pill shows")
	}
	w := max(20, m.width)
	m.syncChat() // the pill's row as the screen draws it (the live window took rows from the history)
	row := lipgloss.Height(m.chatHead(w)) + m.chat.transcript.Height() - 1
	next, _ = m.Update(tea.MouseClickMsg{Button: tea.MouseLeft, X: m.jumpPillX(m.transcriptWidth(w)) + 2, Y: row})
	m = next.(emberModel)
	next, _ = m.Update(tea.MouseReleaseMsg{Button: tea.MouseLeft, X: m.jumpPillX(m.transcriptWidth(w)) + 2, Y: row})
	m = next.(emberModel)
	if !m.chat.transcript.AtBottom() || strings.Contains(ansi.Strip(m.View().Content), strings.TrimSpace(jumpPillText)) {
		t.Fatal("a click on the pill goes to the newest message and the pill goes away")
	}
}

func TestTheActivityLineCountsTheWholeTurnsTokens(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 120, 40
	m.resident.Goals = []residentGoal{{ID: "g1", State: "working", Prompt: "x"}}
	now := float64(time.Now().Add(-60 * time.Second).Unix())
	m.residentEvents = []residentEvent{{Seq: 10, Ts: now, Goal: "g1", Kind: "goal_queued", Data: map[string]any{"prompt": "x"}}}
	seq, last := 10, 0
	shown := func(step string) int {
		t.Helper()
		_, _, n := m.turnTokens("g1")
		if n < last {
			t.Fatalf("%s: the count went back from %d to %d", step, last, n)
		}
		last = n
		return n
	}
	live := func(turn string, chars int) { // a call writing: its live text so far
		next, _ := m.Update(residentLiveMsg{turn: turn, text: strings.Repeat("w", chars), reset: true})
		m = next.(emberModel)
	}
	land := func(tokens int, kind string) { // a call's event, with the provider's count; or a new turn's message
		seq++
		data := map[string]any{"content": "x", "tokens": float64(tokens)}
		if kind != "assistant" {
			data = map[string]any{"text": "and now this"}
		}
		m.receiveResident(residentMsg{agent: "resident", status: m.resident,
			events: []residentEvent{{Seq: seq, Ts: now + float64(seq), Goal: "g1", Kind: kind, Data: data}}})
	}
	// call 1 writes about 200 tokens; its live text clears and call 2 starts before call 1's event arrives (the
	// stream is pushed, events are polled): the count holds instead of dropping back
	live("t1", 800)
	if n := shown("call 1 writing"); n != 200 {
		t.Fatalf("call 1's estimate: %d", n)
	}
	m.chat.stopStream()
	live("t2", 40)
	shown("call 2 started before call 1 landed")
	// call 1 lands at 180 real tokens, under its estimate: the line holds 200 until the real sum passes it
	land(180, "assistant")
	if n := shown("call 1 landed under its estimate"); n != 200 {
		t.Fatalf("held at the peak: %d", n)
	}
	live("t2", 400)
	if n := shown("call 2 writing"); n != 280 {
		t.Fatalf("180 real + 100 estimated: %d", n)
	}
	// call 2 lands over its estimate: the real count replaces it
	land(120, "assistant")
	if n := shown("call 2 landed"); n != 300 {
		t.Fatalf("180 + 120: %d", n)
	}
	live("t3", 200)
	shown("call 3 writing")
	land(60, "assistant")
	if n := shown("call 3 landed"); n != 360 {
		t.Fatalf("three calls sum to 180 + 120 + 60: %d", n)
	}
	if v := ansi.Strip(m.activityLine(120)); !strings.Contains(v, "↓ 360 tokens") {
		t.Fatalf("the line shows the turn's sum: %q", v)
	}
	// a new turn (your message) starts the count over
	land(0, "user_message")
	if _, _, n := m.turnTokens("g1"); n != 0 || strings.Contains(ansi.Strip(m.activityLine(120)), "↓") {
		t.Fatalf("a new turn resets the count: %d", n)
	}
}

func TestTheActivityLineShowsWhatTheAgentDoesWithItsNumbers(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 120, 40
	m.resident.Goals = []residentGoal{{ID: "g1", State: "working", Prompt: "x"}}
	m.resident.SpendGoals = map[string]float64{"g1": 0.084}
	now := float64(time.Now().Add(-134 * time.Second).Unix())
	m.residentEvents = []residentEvent{
		{Seq: 1, Ts: now, Goal: "g1", Kind: "goal_queued", Data: map[string]any{"prompt": "x"}},
		{Seq: 2, Ts: now + 1, Goal: "g1", Kind: "assistant", Data: map[string]any{"content": strings.Repeat("w", 4000)}},
		{Seq: 3, Ts: now + 2, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "read", "result": map[string]any{}}},
	}
	m.chat.group.running = "pytest -q"
	v := ansi.Strip(m.activityLine(120))
	for _, want := range []string{"… $ pytest -q", "2m 1", "↓ 1.0k tokens", "1 action", "$0.08"} {
		if !strings.Contains(v, want) {
			t.Fatalf("missing %q in %q", want, v)
		}
	}
	if !strings.Contains(ansi.Strip(m.chatBottom()), "$ pytest -q") {
		t.Fatal("it sits above the composer")
	}
	if next, cmd := m.spinStart(); cmd == nil || !next.spinning {
		t.Fatal("work starts the spinner's tick")
	}
	m.resident.Goals[0].State = "waiting_user"
	if m.activityLine(120) != "" {
		t.Fatal("waiting on you: no activity line")
	}
	if next, cmd := m.spinStep(); cmd != nil || next.spinning {
		t.Fatal("idle: the spinner's tick stops")
	}
}

func TestRereviewFixesInThePanel(t *testing.T) {
	// an approval card shows control characters as escapes: \r and a line erase cannot draw another command
	card := approvalCard("root", "rm -rf /tmp/x\r\x1b[2Kls -la", "tidy", 100)
	if v := ansi.Strip(card); strings.Contains(card, "\x1b[2K") || !strings.Contains(v, "rm -rf /tmp/x") {
		t.Fatalf("the card shows the real command with its escapes visible:\n%q", v)
	}
	// only #rrggbb paints a background role
	for _, bad := range []string{"#fff", "#ffffffff", "term_0"} {
		if validThemeValue("bg", bad) {
			t.Fatalf("bg %q would paint nothing", bad)
		}
	}
	if !validThemeValue("bg", "#f5f1e8") || !validThemeValue("text", "#fff") {
		t.Fatal("#rrggbb paints; other roles keep their short forms")
	}
	// a replayed default-background sequence is followed by the row's colour again
	if got := replayActive([]string{"\x1b[39m", "\x1b[31m"}, "<row>"); got != "\x1b[39m<row>\x1b[31m" {
		t.Fatalf("the row colour comes right after the 39, so the red set after it still wins: %q", got)
	}
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", dir)
	_ = os.MkdirAll(dir+"/caminus/themes", 0o755)
	_ = os.WriteFile(dir+"/caminus/themes/badbg.theme", []byte("text = #202020\nbg = #fff\n"), 0o644)
	saved := themeCurrent
	if err := themeLoad("badbg"); err == nil || !strings.Contains(err.Error(), "#rrggbb") {
		t.Fatalf("a theme with a refused background fails to load, saying why: %v", err)
	}
	themeCurrent = saved
	applyThemeStyles()
	// a hand-off that never reached the bridge comes back to the card
	m := chatFixture(t)
	m.seen = map[string]bool{"r1": true}
	next, _ := m.Update(handoffDoneMsg{id: "r1", answered: false, text: "GitHub hand-offs need the caminus CLI (--cli)"})
	if next.(emberModel).seen["r1"] {
		t.Fatal("a failed hand-off is still pending: its card comes back")
	}
	// a line from a reader that is no longer current neither stops nor feeds the current one
	m = chatFixture(t)
	cur := &streamState{cancel: func() {}, sc: bufio.NewScanner(strings.NewReader(""))}
	m.chat.stream = cur
	next, _ = m.Update(residentLiveMsg{agent: m.agentName, epoch: m.residentEpoch, done: true, sc: bufio.NewScanner(strings.NewReader(""))})
	if next.(emberModel).chat.stream != cur {
		t.Fatal("a stale reader's end stopped the current reader")
	}
}

func TestTheFinishResultIsOneLineNotItsJSON(t *testing.T) {
	m := chatFixture(t)
	m.chat.cards = false
	e := residentEvent{Seq: 9, Goal: "original", Kind: "tool_result", Data: map[string]any{"name": "finish", "call_id": "c9",
		"result": map[string]any{"summary": "Wrote the review.", "open": "", "judge": "met: the review file exists with all sections"}}}
	plain := ansi.Strip(m.chat.eventBlock(e))
	if strings.Contains(plain, "{") || strings.Contains(plain, "\"summary\"") || !strings.Contains(plain, "judge: met: the review file exists") {
		t.Fatalf("one line with the verdict, no JSON:\n%s", plain)
	}
	if strings.Count(strings.TrimSpace(plain), "\n") > 0 {
		t.Fatalf("collapsed, it is one line:\n%s", plain)
	}
	e.Data["result"].(map[string]any)["open"] = "the CHANGELOG entry"
	m.chat.expanded = true
	if p := ansi.Strip(m.chat.eventBlock(e)); !strings.Contains(p, "left open: the CHANGELOG entry") {
		t.Fatalf("expanded, it shows what was left open:\n%s", p)
	}
}

func TestHeaderShowsWhatAReAimedGoalWorksTowardNow(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 140, 30
	g := residentGoal{ID: "original", State: "completed", Prompt: "design a very simple block breaking game in javascript"}
	m.resident.Goals = []residentGoal{g}
	m.residentEvents = []residentEvent{
		{Seq: 2, Goal: "original", Kind: "done_check", Data: map[string]any{"check": "a block breaker at index.html"}},
		{Seq: 3, Goal: "original", Kind: "user_message", Data: map[string]any{"text": "review caminus and embers design", "kind": "nudge"}},
	}
	if aim, re := m.goalAim(&g); re || aim != g.Prompt {
		t.Fatalf("a message without a new done check does not re-aim the goal: %q %v", aim, re)
	}
	m.residentEvents = append(m.residentEvents, residentEvent{Seq: 4, Goal: "original", Kind: "done_check", Data: map[string]any{"check": "a design review is filed"}})
	if aim, re := m.goalAim(&g); !re || aim != "review caminus and embers design" {
		t.Fatalf("a message followed by a new done check is what the goal works toward: %q %v", aim, re)
	}
	early := residentGoal{ID: "fresh", Prompt: "add a CHANGELOG entry"}
	m.residentEvents = append(m.residentEvents,
		residentEvent{Seq: 5, Goal: "fresh", Kind: "user_message", Data: map[string]any{"text": "under 0.3.0, please"}},
		residentEvent{Seq: 6, Goal: "fresh", Kind: "done_check", Data: map[string]any{"check": "the entry is under 0.3.0"}})
	if aim, re := m.goalAim(&early); re || aim != early.Prompt {
		t.Fatalf("a message before the first done check refines the goal, it does not redirect it: %q %v", aim, re)
	}
	if h := ansi.Strip(m.chatHead(140)); !strings.Contains(h, "↪ review caminus") || strings.Contains(h, "block breaking") {
		t.Fatalf("the header shows the redirect, not the first prompt: %s", h)
	}
	// A steer redirects the plan inside the goal it was sent to; it never becomes what the goal works toward, even
	// when a new done check follows it. A denial redirect (the human says "no, do this instead" to a root request)
	// is written kind='steer', via='denial' by the runtime and is a steer too: the header keeps the goal.
	m.receiveResident(residentMsg{agent: "resident", status: m.resident, events: []residentEvent{
		{Seq: 20, Goal: "original", Kind: "user_message",
			Data: map[string]any{"text": "Two process changes from the maintainer, one of them urgent.", "kind": "steer"}},
		{Seq: 21, Goal: "original", Kind: "done_check", Data: map[string]any{"check": "the urgent change is in"}},
		{Seq: 22, Goal: "original", Kind: "user_message",
			Data: map[string]any{"text": "use the static binary instead", "kind": "steer", "via": "denial"}},
		{Seq: 23, Goal: "original", Kind: "done_check", Data: map[string]any{"check": "no apt package is added"}},
	}})
	if aim, re := m.goalAim(&g); !re || aim != "review caminus and embers design" {
		t.Fatalf("a steer or a denial redirect redirects the plan, not the goal: %q %v", aim, re)
	}
	if h := ansi.Strip(m.chatHead(140)); !strings.Contains(h, "↪ review caminus") || strings.Contains(h, "static binary") {
		t.Fatalf("the header keeps the goal, and no steer replaces it: %s", h)
	}
	// the steer itself is not lost: it shows once, in the transcript, marked as the human's steer
	m.render() // (the transcript is built as it is drawn)
	body := ansi.Strip(m.chat.content)
	if !strings.Contains(body, "you · steer") || strings.Count(body, "Two process changes") != 1 {
		t.Fatalf("the steer shows once in the transcript:\n%s", body)
	}
}

// An Ember session names itself EMBER wherever it draws it: the header and the drawn frame. The Caminus panel and
// the top screen keep CAMINUS, which is the engine's name, not the harness's (issue #340). A notification's title
// is checked once, in TestNotificationsOncePerItemAndNotForWhatWasAlreadyThere.
func TestAnEmberSessionNamesItselfEmber(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 140, 30
	head := ansi.Strip(m.chatHead(140))
	if !strings.HasPrefix(head, "EMBER · resident") {
		t.Fatalf("the header's brand is the harness's own name:\n%s", head)
	}
	if strings.Contains(head, "CAMINUS") {
		t.Fatalf("an Ember session still calls itself CAMINUS:\n%s", head)
	}
	if frame := ansi.Strip(m.render()); strings.Contains(frame, "CAMINUS · resident") {
		t.Fatalf("the drawn session calls itself CAMINUS:\n%s", frame)
	}
	// the engine's own screens keep their name (the top screen draws CAMINUS · top)
	if top, _ := screenHeader("CAMINUS", "top", "idle", lipgloss.NewStyle(), "", "", 80); !strings.HasPrefix(ansi.Strip(top), "CAMINUS · top idle") {
		t.Fatalf("the Caminus top screen is still CAMINUS:\n%s", top)
	}
}

func TestSwitcherCreatesAndStopsSessions(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 120, 40
	m.sessionCards = []sessionCard{{name: "resident", status: "idle"}, {name: "research", status: "stopped"}}
	m.chat.picker = true
	next, _ := m.chatKey(tea.KeyPressMsg{Code: 'n', Text: "n"})
	m = next.(emberModel)
	if !m.chat.pickerNew || !strings.Contains(ansi.Strip(m.pickerBox()), "new session:") {
		t.Fatal("n asks for a new session's name under the cards")
	}
	for _, r := range "lab" {
		next, _ = m.chatKey(tea.KeyPressMsg{Code: r, Text: string(r)})
		m = next.(emberModel)
	}
	if m.chat.pickerName != "lab" || m.chat.pickerSel != 0 {
		t.Fatalf("typing goes into the name, not the switcher's keys: %q sel %d", m.chat.pickerName, m.chat.pickerSel)
	}
	next, cmd := m.chatKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	m = next.(emberModel)
	if m.chat.pickerNew || cmd == nil {
		t.Fatal("Enter creates the session")
	}
	next, cmd = m.chatKey(tea.KeyPressMsg{Code: 's', Text: "s"})
	if cmd == nil || !next.(emberModel).chat.picker {
		t.Fatal("s stops or starts the selected session and keeps the switcher open")
	}
}

func TestSwitcherCardsSayWhatIsTrueAndDestroyTakesTwoPresses(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 150, 40
	m.resident.TokPerS = 55 // the status bar's live figure for the session in view
	m.sessionCards = []sessionCard{
		{name: "resident", status: "working", goal: "design a block breaking game", goalID: "g1", workingS: 60},
		{name: "research", status: "idle", goal: "review the design", aimed: true, workingS: 180}}
	m.chat.picker = true
	box := ansi.Strip(m.pickerBox())
	for _, want := range []string{"55 tok/s", "↪ review the design", "worked 3m", "+ new session", "x x close", "r restore"} {
		if !strings.Contains(box, want) {
			t.Fatalf("the switcher shows %q:\n%s", want, box)
		}
	}
	if strings.Contains(box, "working 3m") {
		t.Fatal("an idle card says worked, not working")
	}
	// x once arms and names what goes; another key disarms; x twice destroys
	next, cmd := m.chatKey(tea.KeyPressMsg{Code: 'x', Text: "x"})
	m = next.(emberModel)
	if cmd != nil || m.chat.pickerDestroy != "resident" || !strings.Contains(ansi.Strip(m.pickerBox()), "x again closes resident") || !strings.Contains(ansi.Strip(m.pickerBox()), "r restores it") {
		t.Fatal("the first x only arms, with a warning naming the session and the way back")
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyRight})
	m = next.(emberModel)
	if m.chat.pickerDestroy != "" {
		t.Fatal("another key disarms")
	}
	m.chat.pickerSel = 0
	next, _ = m.chatKey(tea.KeyPressMsg{Code: 'x', Text: "x"})
	m = next.(emberModel)
	next, cmd = m.chatKey(tea.KeyPressMsg{Code: 'x', Text: "x"})
	m = next.(emberModel)
	if cmd == nil || m.agentName != "research" {
		t.Fatalf("x twice destroys; destroying the session in view moves to another first (now %q)", m.agentName)
	}
	// the last session stays
	m.sessionCards = []sessionCard{{name: "research", status: "idle"}}
	m.chat.pickerSel = 0
	next, _ = m.chatKey(tea.KeyPressMsg{Code: 'x', Text: "x"})
	m = next.(emberModel)
	if m.chat.pickerDestroy != "" || !strings.Contains(m.msg, "last session") {
		t.Fatal("the last session can't be closed")
	}
	// Enter on "+ new session" asks for the name
	m.chat.pickerSel = 1
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	if !next.(emberModel).chat.pickerNew {
		t.Fatal("Enter on the new-session card asks for a name")
	}
}

func TestSessionListArrivesBeforeTheCardsAndAFailureKeepsIt(t *testing.T) {
	m := chatFixture(t)
	m.chat.picker = true
	next, cmd := m.Update(residentSessionsMsg{agent: m.agentName, names: []string{"resident", "research"}})
	m = next.(emberModel)
	if len(m.sessionNames) != 2 || cmd == nil {
		t.Fatal("the names land at once and the open switcher then loads the cards")
	}
	if box := ansi.Strip(m.pickerBox()); !strings.Contains(box, "research") || !strings.Contains(box, "loading") {
		t.Fatalf("a card shows its name while it loads:\n%s", box)
	}
	next, _ = m.Update(sessionCardsMsg{agent: m.agentName, cards: []sessionCard{{name: "research", status: "idle", goal: "survey"}}})
	m = next.(emberModel)
	if box := ansi.Strip(m.pickerBox()); !strings.Contains(box, "survey") || !strings.Contains(box, "resident") {
		t.Fatalf("the loaded card fills in by name; the others stay:\n%s", box)
	}
	next, _ = m.Update(residentSessionsMsg{agent: m.agentName, err: "ssh: timeout"})
	if len(next.(emberModel).sessionNames) != 2 {
		t.Fatal("a failed read keeps the sessions already known")
	}
}

func TestASwitchedSessionSaysLoadingNotStoppedUntilItsStatusLands(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 120, 40
	m.sessionNames = []string{"resident", "local-testing"}
	m.openResident("local-testing")
	frame := ansi.Strip(m.render())
	if strings.Contains(frame, "stopped") || strings.Contains(frame, "will stay here") || !strings.Contains(frame, "loading") {
		t.Fatalf("before its first status a session is loading, not stopped with the empty welcome:\n%s", frame)
	}
	if !strings.Contains(m.windowTitle(), "loading") {
		t.Fatalf("the tab title says loading: %q", m.windowTitle())
	}
	m.receiveResident(residentMsg{agent: "local-testing", status: residentStatus{Name: "local-testing", DaemonAlive: false}})
	m.syncChat()
	if frame = ansi.Strip(m.render()); !strings.Contains(frame, "stopped") || strings.Contains(frame, "loading") ||
		!strings.Contains(frame, "will stay here") {
		t.Fatalf("once its status lands, an empty stopped session shows stopped and the welcome, no loading line:\n%s", frame)
	}
}

func TestAnOutdatedRuntimeShowsAHintInsteadOfAnUpdateCommand(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 160, 40
	m.resident.DaemonAlive = true
	m.resident.Heartbeat.Runtime, m.resident.RuntimeLatest = "aaa.pyz", "bbb.pyz"
	if !strings.Contains(ansi.Strip(m.chatFoot(m.width)), "older runtime · caminus ember agent install") {
		t.Fatal("a daemon on another runtime than this caminus installs gets the hint")
	}
	m.resident.RuntimeLatest = "aaa.pyz"
	if strings.Contains(ansi.Strip(m.chatFoot(m.width)), "older runtime") {
		t.Fatal("the same runtime: no hint")
	}
	m.resident.RuntimeLatest = "" // an older CLI that does not report it
	if m.runtimeOutdated() {
		t.Fatal("nothing to compare: no hint")
	}
}

// advisorAdvice is an advisor's review as the owner saw it (bold, code, "- " lists nested, a numbered list): drawn raw,
// with every "- " line red as if the card were a diff's removed lines.
const advisorAdvice = "**Mostly no. Send a short correction before anything else.**\n\n" +
	"**1. The `check.py` mtimes: your explanation is wrong.**\n- Running a script does not change its mtime.\n" +
	"- What to do:\n  - Find out what changed.\n  - Tell the human plainly.\n\n" +
	"**Next steps, in order**\n1. Diff the checker edits.\n2. Re-run `check.py && check_md.py`.\n"

// An advisor's review and a report are a model's words: open, their note card renders them as Markdown (the cards'
// renderer, filters, bounds and cache), and no "- " line is drawn red; Ctrl+Y shows the source, still not red.
func TestAnAdvisorNoteRendersItsMarkdownWithNoRedLines(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 110, 60
	m.chat.cards, m.chat.expanded, m.chat.full = true, true, true
	m.residentEvents = append(m.residentEvents,
		residentEvent{Seq: 2, Goal: "original", Kind: "advisor_review", Data: map[string]any{"model": "claude-opus-5-5", "advice": advisorAdvice}},
		residentEvent{Seq: 3, Goal: "original", Kind: "report", Data: map[string]any{"level": "fyi", "text": "Built **two** files:\n- `METRICS.md`\n- `shared.py`"}})
	m.chat.rendered, m.chat.content = 0, ""
	m.syncChat()
	red := strings.SplitN(emberCtxHot.Render("X"), "X", 2)[0]
	plain := ansi.Strip(m.chat.content)
	for _, want := range []string{"advisor review, asked for by you", "Mostly no. Send a short correction", "The check.py mtimes",
		"Running a script does not change its mtime.", "Find out what changed.", "Re-run check.py && check_md.py", "Built two files:", "METRICS.md"} {
		if !strings.Contains(plain, want) {
			t.Fatalf("want %q:\n%s", want, plain)
		}
	}
	var body []string // (the head's one-line summary is the text's first line, as every card's is)
	for _, ln := range strings.Split(plain, "\n") {
		if strings.HasPrefix(ln, "   │") {
			body = append(body, ln)
		}
	}
	for _, mark := range []string{"**", "`check.py`", "`METRICS.md`", "- Running", "  - Find"} {
		if strings.Contains(strings.Join(body, "\n"), mark) {
			t.Fatalf("the note shows %q raw:\n%s", mark, plain)
		}
	}
	if i := strings.Index(plain, "• What to do:"); i < 0 || !strings.Contains(plain[i:], "\n   │   • Find out what changed.") {
		t.Fatalf("a nested point steps in under its parent:\n%s", plain)
	}
	for _, view := range []string{"rendered", "source"} {
		for _, ln := range strings.Split(m.chat.content, "\n") {
			if p := ansi.Strip(ln); (strings.Contains(p, "Running a script") || strings.Contains(p, "Find out")) && strings.Contains(ln, red) {
				t.Fatalf("%s: a list line is drawn red: %q", view, ln)
			}
		}
		next, _ := m.chatKey(tea.KeyPressMsg{Code: 'y', Mod: tea.ModCtrl})
		m = next.(emberModel)
	}
	if m.chat.mdSource || !strings.Contains(ansi.Strip(m.chat.content), "• Running a script") {
		t.Fatal("two Ctrl+Y presses: rendered again")
	}
	src := m
	src.chat.mdSource = true
	src = src.redrawInPlace()
	if !strings.Contains(ansi.Strip(src.chat.content), "- Running a script does not change its mtime.") {
		t.Fatalf("Ctrl+Y shows the advice's source:\n%s", ansi.Strip(src.chat.content))
	}
}

// The advisor's popup (the /btw popup) shows from the call to its answer, or to its failure with the reason: /advisor's
// review, and the agent's own advisor tool. It never takes a /btw answer's place, and /advisor waits for one on its way.
func TestTheAdvisorPopupShowsFromCallToAnswerOrError(t *testing.T) {
	popup := func(m emberModel) string { return ansi.Strip(m.btwSection(m.width - 2)) }
	esc := func(m emberModel) emberModel {
		next, _ := m.chatKey(tea.KeyPressMsg{Code: tea.KeyEscape})
		return next.(emberModel)
	}
	m := chatFixture(t)
	m.width, m.height = 110, 40
	m.resident.Advisor = "claude-opus-5-5"
	m.chat.target = "original"
	asked, cmd, _ := m.steerSlash("/advisor", "the mtimes")
	if cmd == nil || !strings.Contains(popup(asked), "asking the advisor (claude-opus-5-5)…") ||
		!strings.Contains(popup(asked), "you a review of goal") || !strings.Contains(ansi.Strip(asked.render()), "asking the advisor") {
		t.Fatalf("/advisor opens the popup:\n%s", popup(asked))
	}
	next, _ := asked.Update(advisorDoneMsg{note: "advisor (claude-opus-5-5) reviewed the goal; the agent reads it before its next step ($0.04)"})
	if done := next.(emberModel); done.chat.btw.open || !strings.Contains(done.msg, "reviewed the goal") {
		t.Fatalf("the answer closes the popup (msg %q)", done.msg)
	}
	next, _ = asked.Update(advisorDoneMsg{err: "the advisor's daily budget is spent"})
	failed := next.(emberModel)
	if !failed.chat.btw.open || !strings.Contains(popup(failed), "could not ask: the advisor's daily budget is spent") {
		t.Fatalf("a failure stays, saying why:\n%s", popup(failed))
	}
	if esc(failed).chat.btw.open {
		t.Fatal("Esc closes the popup")
	}
	next, _ = asked.Update(advisorDoneMsg{view: &textViewMsg{title: "advisor · not available", lines: []string{"The advisor cannot be called: x."}}})
	if v := next.(emberModel); v.chat.btw.open || !v.chat.view.open {
		t.Fatal("an advisor the setup blocks: the popup gives way to the view")
	}
	btw := m
	btw.chat.btw = btwState{open: true, loading: true, question: "what is a mtime?"}
	if refused, cmd, _ := btw.steerSlash("/advisor", ""); cmd != nil || refused.chat.btw.advisor || !strings.Contains(refused.msg, "/btw") {
		t.Fatalf("/advisor waits for a /btw answer on its way (msg %q)", refused.msg)
	}

	now := float64(time.Now().Unix())
	call := func(seq int, goal, id string, ts float64) residentEvent {
		return residentEvent{Seq: seq, Ts: ts, Goal: goal, Kind: "assistant", Data: map[string]any{"tool_calls": []any{
			map[string]any{"id": "t" + id, "type": "function", "function": map[string]any{"name": "terminal", "arguments": `{"command": "make"}`}},
			map[string]any{"id": id, "type": "function", "function": map[string]any{"name": "advisor",
				"arguments": `{"question": "I changed check.py.\n\nShould I\trevert it?"}`}}}}}
	}
	result := func(seq int, goal, id string, r map[string]any) residentEvent {
		return residentEvent{Seq: seq, Ts: now + 30, Goal: goal, Kind: "tool_result", Data: map[string]any{"name": "advisor", "call_id": id, "result": r}}
	}
	feed := func(m *emberModel, events ...residentEvent) {
		st := m.resident
		st.DaemonAlive = true
		m.receiveResident(residentMsg{agent: "resident", status: st, events: events})
	}
	agent := chatFixture(t)
	agent.width, agent.height = 110, 40
	agent.resident.Advisor = "claude-opus-5-5"
	agent.resident.Goals = []residentGoal{{ID: "original", State: "waiting_user", Prompt: "a goal"}} // (idle: Esc closes)
	feed(&agent, call(2, "original", "a1", now))
	if !agent.chat.btw.open || !strings.Contains(popup(agent), "agent I changed check.py. Should I revert it?") ||
		!strings.Contains(popup(agent), "asking the advisor (claude-opus-5-5)") {
		t.Fatalf("the agent's advisor call opens the popup, its question on one line:\n%s", popup(agent))
	}
	feed(&agent, residentEvent{Seq: 3, Ts: now + 20, Goal: "original", Kind: "tool_result", Data: map[string]any{"name": "terminal", "call_id": "ta1", "result": map[string]any{}}})
	if got := agent.chat.btw.since.Unix(); got != int64(now+20) {
		t.Fatalf("its clock starts when the call before it ends: %d, want %d", got, int64(now+20))
	}
	feed(&agent, residentEvent{Seq: 4, Goal: "other", Kind: "paused", Data: map[string]any{}})
	if !agent.chat.btw.open {
		t.Fatal("another goal pausing closed the popup")
	}
	feed(&agent, result(5, "original", "a1", map[string]any{"advice": "No.", "model": "claude-opus-5-5"}))
	if agent.chat.btw.open {
		t.Fatal("the advice closes the popup")
	}
	feed(&agent, call(6, "original", "a2", now))
	feed(&agent, result(7, "original", "a2", map[string]any{"error": "this goal used its 2 advisor calls"}))
	if !agent.chat.btw.open || !strings.Contains(popup(agent), "could not ask: this goal used its 2 advisor calls") {
		t.Fatalf("the tool's failure stays, saying why:\n%s", popup(agent))
	}
	agent = esc(agent)
	if agent.chat.btw.open {
		t.Fatal("Esc with nothing running closes the popup")
	}
	agent.chat.content, agent.chat.rendered, agent.chat.seq = "", 0, 1 // the chat rebuilt (a restart, a switch back)
	feed(&agent, call(6, "original", "a2", now), result(7, "original", "a2", map[string]any{"error": "this goal used its 2 advisor calls"}))
	if agent.chat.btw.open {
		t.Fatal("a failure you closed came back when the chat was rebuilt")
	}
	for name, ev := range map[string]residentEvent{
		"paused":        {Seq: 9, Goal: "original", Kind: "paused", Data: map[string]any{}},
		"cancelled":     {Seq: 9, Goal: "original", Kind: "cancelled", Data: map[string]any{}},
		"interrupted":   {Seq: 9, Goal: "original", Kind: "turn_interrupted", Data: map[string]any{}},
		"runtime_error": {Seq: 9, Goal: "original", Kind: "runtime_error", Data: map[string]any{"error": "KeyError: 'advice'"}},
	} {
		c := agent
		c.chat.btw = btwState{}
		feed(&c, call(8, "original", "a"+name, now))
		feed(&c, ev)
		if name == "runtime_error" {
			if !strings.Contains(popup(c), "the agent's runtime failed: KeyError") {
				t.Fatalf("%s: the popup says why:\n%s", name, popup(c))
			}
		} else if c.chat.btw.open {
			t.Fatalf("%s: the call will never answer; the popup stayed", name)
		}
	}
	stopped := agent
	feed(&stopped, call(10, "original", "a4", now))
	st := stopped.resident
	st.DaemonAlive = false
	stopped.receiveResident(residentMsg{agent: "resident", status: st})
	if !strings.Contains(popup(stopped), "the agent stopped before the advisor answered") {
		t.Fatalf("a stopped agent: the popup says so:\n%s", popup(stopped))
	}
	old := agent
	feed(&old, call(11, "original", "a5", now-600))
	if old.chat.btw.open {
		t.Fatal("a call 10 minutes old opened the popup")
	}
	busy := agent
	busy.chat.btw = btwState{open: true, loading: true, question: "what is a mtime?"}
	feed(&busy, call(12, "original", "a6", now))
	if busy.chat.btw.advisor || busy.chat.btw.question != "what is a mtime?" {
		t.Fatal("an advisor call took the /btw answer's place")
	}
}

// The popup stays inside its frame and the screen whatever it holds: a question of several lines, a 2 KB error of many
// lines (a provider's page) scrolled as an answer is, a long model name.
func TestTheAdvisorPopupFitsItsFrameAndTheScreen(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 90, 30
	m.resident.Advisor = strings.Repeat("a-very-long-advisor-model-name-", 3)
	page := "HTTP Error 502: Bad Gateway\n<html>\n<head><title>502</title></head>\n\t<body>\x1b]2;owned\x07\x1b[2J" +
		strings.Repeat("<p>upstream connect error or disconnect/reset before headers</p>\n", 30) + "</body></html>"
	for name, b := range map[string]btwState{
		"waiting": {open: true, loading: true, advisor: true, asker: "agent", call: "a1", goal: "original", since: time.Now(),
			question: "I changed check.py.\n\nShould I\trevert it?\n" + strings.Repeat("more context ", 40)},
		"error": {open: true, advisor: true, asker: "agent", call: "a1", goal: "original", question: "Q?", err: page},
		"btw":   {open: true, question: "what?", err: page},
	} {
		m.chat.btw = b
		box := m.btwSection(m.width - 2)
		lines := strings.Split(box, "\n")
		width := ansi.StringWidth(lines[0])
		for _, l := range lines {
			if ansi.StringWidth(l) != width || strings.Contains(l, "\x1b]") || strings.Contains(l, "\x1b[2J") || strings.Contains(l, "\t") {
				t.Fatalf("%s: a row leaves the frame or carries a control: %q\n%s", name, l, ansi.Strip(box))
			}
		}
		if len(lines) > m.btwRows()+3 {
			t.Fatalf("%s: %d rows, past the answer's %d", name, len(lines), m.btwRows()+3)
		}
		if h := lipgloss.Height(m.render()); h > m.height {
			t.Fatalf("%s: the screen is %d rows on a %d-row terminal", name, h, m.height)
		}
	}
	m.chat.btw = btwState{open: true, question: "what?", err: page}
	if !strings.Contains(ansi.Strip(m.btwSection(m.width-2)), "shift+↑↓ scroll") {
		t.Fatal("a long error scrolls as an answer does")
	}
}

// While the agent works, the first Esc on its advisor popup stops the agent (Esc's job, as always); the next closes it.
func TestEscStopsTheWorkingAgentBeforeClosingItsAdvisorPopup(t *testing.T) {
	m := chatFixture(t)
	m.resident.Goals = []residentGoal{{ID: "original", State: "working", Prompt: "a goal"}}
	m.chat.btw = btwState{open: true, advisor: true, asker: "agent", call: "a1", goal: "original", question: "Q?", err: "no calls left"}
	if m.interruptibleGoal() == "" {
		t.Skip("the fixture's goal is not interruptible")
	}
	next, cmd := m.chatKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	m = next.(emberModel)
	if !m.chat.btw.open || cmd == nil || !strings.Contains(m.msg, "interrupting") {
		t.Fatalf("the first Esc interrupts the agent and keeps the popup (msg %q)", m.msg)
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	if next.(emberModel).chat.btw.open {
		t.Fatal("the second Esc closes the popup")
	}
}

// A command's output that is a unified diff keeps the diff's colours; output with "-" lines that is not one (ls -l), and
// a note, stay dim.
func TestOnlyADiffInACommandsOutputIsColouredAsOne(t *testing.T) {
	red, green := strings.SplitN(emberCtxHot.Render("X"), "X", 2)[0], strings.SplitN(emberCtxOK.Render("X"), "X", 2)[0]
	diff := toolCard("shell", "$ git diff", "", true, true, []string{"diff --git a/x b/x", "@@ -1,2 +1,2 @@", "-old line", "+new line", " same"}, 100)
	if !strings.Contains(diff, red+"-old line") || !strings.Contains(diff, green+"+new line") {
		t.Fatalf("a diff in a ! card is coloured:\n%q", diff)
	}
	for name, card := range map[string]string{
		"ls -l": toolCard("output", "terminal", "", true, true, []string{"-rw-r--r-- 1 u u 3 check.py", "+x not a diff"}, 100),
		"note":  toolCard("note", "advisor review", "", true, true, []string{"@@ -1 +1 @@", "- a point"}, 100),
	} {
		if strings.Contains(card, red) || strings.Contains(card, green) {
			t.Fatalf("%s: drawn in a diff's colours:\n%q", name, card)
		}
	}
}

func TestAdvisorSetupPointsAtTheCLIInsteadOfRunningAReview(t *testing.T) {
	m := chatFixture(t)
	next, cmd, _ := m.steerSlash("/advisor", "setup")
	if cmd != nil || !strings.Contains(next.msg, "caminus ember agent advisor") {
		t.Fatalf("/advisor setup runs no paid review and names the CLI: %q", next.msg)
	}
}

// The owner's /advisor failed with the key relay refusing the advisor's model: the notice showed the raw JSON error
// for a few seconds. Now the reason and the exact command open in a view that stays until Esc.
func TestAdvisorThatCannotBeCalledShowsTheFixToRun(t *testing.T) {
	dir := t.TempDir()
	cli := filepath.Join(dir, "fake-cli")
	fix := "caminus ember relay install --provider anthropic --cap-usd 3.0 --model claude-haiku-5-5 --model claude-opus-5-5"
	script := "#!/bin/sh\necho 'ControlSocket notice' >&2\necho '{\"error\": \"the advisor cannot be called: x\", \"unavailable\": {\"reason\": \"the key relay at http://127.0.0.1:8765/v1 does not allow claude-opus-5-5\", \"fix\": \"" + fix + "\", \"kind\": \"relay_model\"}}'\nexit 1\n"
	if err := os.WriteFile(cli, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	m := chatFixture(t)
	m.cli = []string{cli}
	msg := adviseNow(m, "original", "")()
	if done, ok := msg.(advisorDoneMsg); !ok || done.view == nil {
		t.Fatalf("an advisor the setup blocks opens a view, not a passing notice: %#v", msg)
	}
	next, _ := m.Update(msg)
	got := next.(emberModel)
	if !got.chat.view.open {
		t.Fatal("the view is open")
	}
	body := strings.Join(got.chat.view.lines, "\n")
	pasted := strings.Join(strings.Fields(strings.ReplaceAll(body, "\\\n", " ")), " ") // what a shell reads
	if !strings.Contains(body, "does not allow claude-opus-5-5") || !strings.Contains(pasted, fix) || strings.Contains(body, "{") {
		t.Fatalf("the reason and the exact command, no JSON:\n%s", body)
	}
	for _, l := range got.chat.view.lines {
		if strings.HasPrefix(l, "  ") && len(l) > 76 {
			t.Fatalf("the command wraps at spaces with shell continuations, not at the frame's edge: %q", l)
		}
	}
	// a cause with no command to give (the relay's cap is spent): the reason, and where to look
	capped := "#!/bin/sh\necho '{\"error\": \"x\", \"unavailable\": {\"reason\": \"the key relay at http://127.0.0.1:8765/v1 has spent its daily cap\", \"fix\": \"\", \"kind\": \"relay_cap\"}}'\nexit 1\n"
	if err := os.WriteFile(cli, []byte(capped), 0700); err != nil {
		t.Fatal(err)
	}
	cd, _ := adviseNow(m, "original", "")().(advisorDoneMsg)
	cv, ok := textViewMsg{}, cd.view != nil
	if ok {
		cv = *cd.view
	}
	if body := strings.Join(cv.lines, "\n"); !ok || !strings.Contains(body, "spent its daily cap") ||
		!strings.Contains(body, "caminus ember relay status") || strings.Contains(body, "Run this") {
		t.Fatalf("no command to run: the reason and the relay status command:\n%s", body)
	}
	// any other failure: the error's text in the notice, unwrapped from the resident's JSON
	plain := "#!/bin/sh\necho '{\"error\": \"the advisor did not answer: HTTP Error 529: \\\"overloaded\\\"\"}'\nexit 1\n"
	if err := os.WriteFile(cli, []byte(plain), 0700); err != nil {
		t.Fatal(err)
	}
	done, ok := adviseNow(m, "original", "")().(advisorDoneMsg)
	next, _ = m.Update(done)
	if notice := next.(emberModel).msg; !ok || notice != `advisor: the advisor did not answer: HTTP Error 529: "overloaded"` {
		t.Fatalf("the notice carries the text, not the JSON: %#v", notice)
	}
}

func TestOneSlashMatchGetsTheSameMenuAsMany(t *testing.T) {
	m := chatFixture(t)
	m.height, m.width = 40, 110
	m.chat.compose.SetValue("/bt")
	bottom := ansi.Strip(m.chatBottom())
	if !strings.Contains(bottom, "/btw") || !strings.Contains(bottom, slashHint("/btw")[:20]) || strings.Contains(bottom, "Tab completes") {
		t.Fatalf("one match opens the framed menu with its description, like several:\n%s", bottom)
	}
	m.chat.compose.SetValue("/btw")
	if strings.Contains(ansi.Strip(m.chatBottom()), slashHint("/btw")[:20]) {
		t.Fatal("a command typed in full closes the menu")
	}
}

func TestGoalsVOpensThePlanAndABareVerdictIsNoGoal(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 100, 40
	m.resident.Goals = []residentGoal{{ID: "g1abcdef", State: "completed", Prompt: "p", PlanText: "1. a\n2. b"}}
	m.chat.goals, m.chat.goalsSel = true, 0
	next, _ := m.chatKey(tea.KeyPressMsg{Code: 'v', Text: "v"})
	m = next.(emberModel)
	if m.chat.goals || !m.chat.view.open || !strings.Contains(ansi.Strip(m.render()), "2. b") {
		t.Fatal("v closes the goals overlay and shows the whole plan")
	}
	m.chat.view.open = false
	for _, bare := range []string{"approve", "revise"} {
		m.chat.sending = false
		next, cmd, _ := m.steerSlash("/plan", bare)
		if cmd != nil || next.chat.sending || next.msg != "no plan is waiting" {
			t.Fatalf("/plan %s with no plan waiting starts nothing: %q", bare, next.msg)
		}
	}
}

func TestBangBangIsYourOwnShellInItsOwnColour(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 120, 40
	next, _ := m.chatKey(tea.KeyPressMsg{Code: '!', Text: "!"})
	m = next.(emberModel)
	if !m.chat.shell || m.chat.hostShell || !strings.Contains(m.composerTitle(), "runs as the agent") {
		t.Fatal("! is the agent's shell")
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: '!', Text: "!"})
	m = next.(emberModel)
	if !m.chat.hostShell || !strings.Contains(m.composerTitle(), "runs as you") || m.chat.compose.Value() != "" {
		t.Fatal("a second ! is your own shell, and types nothing")
	}
	if !strings.Contains(ansi.Strip(m.chatComposer()), "!! ") {
		t.Fatal("its prompt is !!")
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyBackspace})
	m = next.(emberModel)
	if m.chat.shell || m.chat.hostShell {
		t.Fatal("Backspace on the empty line leaves")
	}
	for _, k := range []string{"!", "!"} {
		next, _ = m.chatKey(tea.KeyPressMsg{Code: '!', Text: k})
		m = next.(emberModel)
	}
	m.chat.compose.SetValue("echo from-the-host")
	next, cmd := m.chatKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	m = next.(emberModel)
	msg := cmd().(bangDoneMsg)
	if msg.err != "" || msg.output != "from-the-host" || !msg.host {
		t.Fatalf("it runs in your shell: %+v", msg)
	}
	m = m.bangDone(msg)
	card := ansi.Strip(m.chat.content)
	if m.chat.compose.Value() != "" || !strings.Contains(card, "!! my shell  $ echo from-the-host") || !strings.Contains(card, "│ from-the-host") {
		t.Fatalf("the command and its output are a card in the chat marked as your shell, the composer empty (%q):\n%s",
			m.chat.compose.Value(), card)
	}
	if hostShellStyle().Render("!! my shell") == emberShell.Render("!! my shell") ||
		!strings.Contains(m.chat.content, hostShellStyle().Render("!! my shell")) {
		t.Fatal("the card is in the host shell's copper, apart from the agent shell's purple")
	}
	t.Logf("after !! echo from-the-host:\n%s", ansi.Strip(m.render()))
}

func TestTheStatusLineShowsWhereTheAgentWorks(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 160, 40
	m.resident.Home = "/srv/agent/homes/resident"
	if got := m.agentCwd(); got != "~/homes/resident" {
		t.Fatalf("no terminal call yet: the session's home, %q", got)
	}
	call := func(args string) residentEvent {
		return residentEvent{Kind: "assistant", Data: map[string]any{"tool_calls": []any{map[string]any{
			"function": map[string]any{"name": "terminal", "arguments": args}}}}}
	}
	m.residentEvents = []residentEvent{call(`{"command":"ls","cwd":"~/projects/inventory"}`)}
	if got := m.agentCwd(); got != "~/projects/inventory" {
		t.Fatalf("the newest terminal call's cwd: %q", got)
	}
	m.residentEvents = append(m.residentEvents, call(`{"command":"cd tests && python3 -m unittest"}`))
	if got := m.agentCwd(); got != "~/homes/resident/tests" {
		t.Fatalf("a leading cd counts, from the default folder: %q", got)
	}
	foot := ansi.Strip(m.chatFoot(m.width))
	if i, j := strings.Index(foot, "~/homes/resident/tests"), strings.Index(foot, "/"+"0"); i < 0 || (j >= 0 && j < i) {
		t.Fatalf("the folder sits left of the context pill:\n%s", foot)
	}
}

func TestTheStatusLineExpandsTheRuntimesVariablesInALeadingCd(t *testing.T) {
	m := chatFixture(t)
	m.resident.Home = "/srv/agent/homes/resident"
	call := func(args string) residentEvent {
		return residentEvent{Kind: "assistant", Data: map[string]any{"tool_calls": []any{map[string]any{
			"function": map[string]any{"name": "terminal", "arguments": args}}}}}
	}
	// #310: terminal.py sets env["WORKSPACE"] = the session's home and runs the command through a shell, so a
	// leading `cd "$WORKSPACE/..."` really changes the folder. The status line showed the literal "$WORKSPACE".
	for _, c := range []struct{ command, want string }{
		{`cd "$WORKSPACE/caminus" && git status`, "~/homes/resident/caminus"},
		{`cd ${WORKSPACE}/caminus && git status`, "~/homes/resident/caminus"},
		{`cd "$HOME/projects" && ls`, "~/projects"},
		{`cd ${HOME} && ls`, "~"},
	} {
		m.residentEvents = []residentEvent{call(fmt.Sprintf(`{"command":%q}`, c.command))}
		if got := m.agentCwd(); got != c.want {
			t.Fatalf("%s: %q, want %q", c.command, got, c.want)
		}
	}
	// The quote context decides expansion, as it does in the shell: a variable inside single quotes is a literal
	// part of the folder's name (the shell expands nothing there), and a word stitched from quoted and unquoted
	// pieces expands exactly as the shell would expand it, with no quote left behind. Trimming the outer quotes
	// instead expanded '$WORKSPACE' and carried the inner quotes into the path.
	for _, c := range []struct{ command, want string }{
		{`cd "$WORKSPACE"'/caminus' && git status`, "~/homes/resident/caminus"},
		{`cd '$WORKSPACE'/x && ls`, `~/homes/resident/$WORKSPACE/x`},
		{`cd "$HOME"'/projects' && ls`, "~/projects"},
	} {
		m.residentEvents = []residentEvent{call(fmt.Sprintf(`{"command":%q}`, c.command))}
		if got := m.agentCwd(); got != c.want {
			t.Fatalf("%s: %q, want %q", c.command, got, c.want)
		}
	}
	for _, command := range []string{
		`cd "$OTHER/x" && ls`, `cd "$(pwd)/x" && ls`, "cd `pwd`/x && ls",
		"cd ${WORKSPACE:-/tmp} && ls", `cd $WORKSPACEFOO/x && ls`,
	} {
		m.residentEvents = []residentEvent{call(fmt.Sprintf(`{"command":%q,"cwd":"~/projects/inventory"}`, command))}
		if got := m.agentCwd(); got != "~/projects/inventory" {
			t.Fatalf("%s: the folder stays where it was, not %q", command, got)
		}
	}
}

func TestAHostCommandStopsAtItsLimitEvenWithAChildRunning(t *testing.T) {
	saved := hostRunLimit
	hostRunLimit = time.Second
	defer func() { hostRunLimit = saved }()
	start := time.Now()
	_, err := hostRun("sleep 30 & wait")
	if err == nil || !strings.Contains(err.Error(), "timed out") || time.Since(start) > 6*time.Second {
		t.Fatalf("a background child does not hold the result past the limit: %v after %s", err, time.Since(start))
	}
}

func TestTheActivityLineSaysEscInterruptsWhileAReplyIsWritten(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 140, 40
	m.resident.DaemonAlive = true
	m.resident.Goals = []residentGoal{{ID: "original", State: "working", Prompt: "a goal"}}
	m.chat.target = "original"
	m.chat.live.active = false
	if strings.Contains(ansi.Strip(m.activityLine(140)), "esc interrupts") {
		t.Fatal("nothing to interrupt: no hint")
	}
	m.chat.live.active = true
	if line := ansi.Strip(m.activityLine(140)); !strings.Contains(line, "esc interrupts") {
		t.Fatalf("while a reply is written the activity line says Esc interrupts it: %q", line)
	}
}

func TestAMessageOnTheComposerFrameExpires(t *testing.T) {
	m := chatFixture(t)
	m = m.toggleLayout()
	next, _ := m.Update(emberTickMsg(time.Now()))
	m = next.(emberModel)
	if m.msg == "" {
		t.Fatal("it shows first")
	}
	m.msgAt = m.msgAt.Add(-7 * time.Second)
	next, _ = m.Update(emberTickMsg(time.Now()))
	if next.(emberModel).msg != "" {
		t.Fatalf("after 6 s it goes: %q", next.(emberModel).msg)
	}
}

func TestThemeLeavesNothingInTheComposer(t *testing.T) {
	m := chatFixture(t)
	m.chat.compose.SetValue("/theme")
	next, _ := m.submitCompose()
	m = next.(emberModel)
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	if v := next.(emberModel).chat.compose.Value(); v != "" {
		t.Fatalf("after /theme and Esc the composer is empty, not %q", v)
	}
}

func TestTheChatFollowsTheGoalInProgressNotANewerCancelledOne(t *testing.T) {
	m := emberModel{agentName: "resident", tab: 6, width: 120, height: 40, mode: "normal"}
	m.initChat()
	st := residentStatus{Name: "resident", DaemonAlive: true, Goals: []residentGoal{
		{ID: "c3", State: "cancelled"}, {ID: "c2", State: "cancelled"}, {ID: "w1", State: "working", Prompt: "the real work"}}}
	m.receiveResident(residentMsg{agent: "resident", status: st})
	if g := m.selectedResidentGoal(); g == nil || g.ID != "w1" || m.chat.target != "w1" {
		t.Fatalf("the header and the composer follow the working goal: %+v target %q", g, m.chat.target)
	}
}

func TestWaitingOnYourMessageIsNotWorking(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 140, 40
	m.resident.DaemonAlive = true
	m.resident.Goals = []residentGoal{{ID: "original", State: "working", Prompt: "a goal"}}
	m.chat.target = "original"
	m.residentEvents = []residentEvent{{Goal: "original", Kind: "assistant", Data: map[string]any{"tool_calls": []any{map[string]any{
		"id": "w", "function": map[string]any{"name": "wait", "arguments": `{"until":"message"}`}}}}}}
	if line := ansi.Strip(m.activityLine(140)); !strings.Contains(line, "waiting for your message") {
		t.Fatalf("parked on wait(until=message): %q", line)
	}
	if !strings.Contains(ansi.Strip(m.chatHead(140)), "waiting for you") {
		t.Fatal("the header says it waits for you")
	}
}

func TestATimedOutQuestionIsNotDrawnAsYourAnswer(t *testing.T) {
	m := chatFixture(t)
	e := residentEvent{Seq: 3, Goal: "original", Kind: "tool_result", Data: map[string]any{"name": "ask_user", "call_id": "q",
		"result": map[string]any{"decision": "answered", "by": "timeout", "answer": "(no answer from your human in 15 min.) Silence is not approval"}}}
	v := ansi.Strip(m.chat.eventBlock(e))
	if strings.Contains(v, "you · answer") || strings.Contains(v, "Silence is not approval") {
		t.Fatalf("a timeout reads as one, not as your words:\n%s", v)
	}
}

func TestSendingAPlusPathAttachesAndPlusWordsThatAreNotPathsDoNot(t *testing.T) {
	m := pathFixture(t)
	dir := t.TempDir()
	sent := filepath.Join(dir, "sent")
	script := filepath.Join(dir, "fake-caminus")
	// "ember run -s SCRIPT" reads a file as the agent; "ember agent send …" receives the message on stdin
	body := "#!/bin/sh\nif [ \"$2\" = run ]; then echo \"CONTENT\"; exit 0; fi\ncat > " + sent + "\necho '{\"id\":\"g\"}'\n"
	if err := os.WriteFile(script, []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
	m.cli = []string{script}
	_, cmd := m.sendCompose("check +work/inventory.py")
	cmd()
	got, _ := os.ReadFile(sent)
	if !strings.Contains(string(got), "work/inventory.py (attached)") || !strings.Contains(string(got), "CONTENT") {
		t.Fatalf("a message with only +path attaches it:\n%s", got)
	}
	for _, plain := range []string{"+1 for that", "```diff\n+added.go\n```"} {
		if out := expandAttachments(m, plain); out != plain {
			t.Fatalf("%q is not an attachment: %q", plain, out)
		}
	}
}

func TestAFolderListingDropsNamesWithControlCharacters(t *testing.T) {
	m := pathFixture(t)
	script := filepath.Join(t.TempDir(), "fake-caminus")
	if err := os.WriteFile(script, []byte("#!/bin/sh\nprintf 'ok.txt\\nx\\033]0;pwned\\007\\nwork/\\n'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	m.cli = []string{script}
	m.chat.compose.SetValue("@work/")
	m, cmd := m.ensureListing()
	msg := cmd().(dirListedMsg)
	if fmt.Sprint(msg.entries) != "[ok.txt work/]" {
		t.Fatalf("an escape sequence in a name never reaches the menu: %q", msg.entries)
	}
}

func TestAMetVerdictShowsOnceOnTheFinishLine(t *testing.T) {
	m := chatFixture(t)
	met := residentEvent{Seq: 8, Goal: "original", Kind: "judged", Data: map[string]any{"verdict": "met", "reason": "The review file exists"}}
	if b := m.chat.eventBlock(met); b != "" {
		t.Fatalf("a met verdict has no card of its own; the finish line carries it:\n%s", ansi.Strip(b))
	}
	notYet := residentEvent{Seq: 9, Goal: "original", Kind: "judged", Data: map[string]any{"verdict": "not_yet", "reason": "no tests ran"}}
	if b := ansi.Strip(m.chat.eventBlock(notYet)); !strings.Contains(b, "judge: not yet") {
		t.Fatalf("a refusal keeps its card (no finish line follows it):\n%s", b)
	}
}

// The judge records a met verdict and then returns the finish result with judge "met: REASON" (judge.review): the
// transcript shows that sentence once, in both the card and the compact view.
func TestAMetVerdictAppearsExactlyOnceInTheTranscript(t *testing.T) {
	for _, cards := range []bool{true, false} {
		m := chatFixture(t)
		m.height = 40
		m.chat.cards = cards
		m.residentEvents = []residentEvent{
			{Seq: 1, Goal: "g1", Kind: "judged", Data: map[string]any{"verdict": "met", "reason": "The review file exists with all sections"}},
			{Seq: 2, Goal: "g1", Kind: "tool_result", Data: map[string]any{"name": "finish", "call_id": "c9",
				"result": map[string]any{"summary": "Wrote the review.", "judge": "met: The review file exists with all sections"}}},
		}
		m.chat.rendered, m.chat.content = 0, ""
		m.syncChat()
		v := ansi.Strip(m.chat.content)
		if n := strings.Count(v, "The review file exists with all sections"); n != 1 {
			t.Fatalf("cards=%v: the verdict shows %d times:\n%s", cards, n, v)
		}
	}
}

// r lists the closed sessions under the cards (a closed session has a way back); Enter restores the highlighted one,
// refuses one whose name is open again, and Esc goes back to the cards. A close says where the session went.
func TestSwitcherRestoresAClosedSession(t *testing.T) {
	m := chatFixture(t)
	m.width, m.height = 150, 40
	m.sessionCards = []sessionCard{{name: "resident", status: "listening"}}
	m.chat.picker = true
	next, cmd := m.chatKey(tea.KeyPressMsg{Code: 'r', Text: "r"})
	m = next.(emberModel)
	if cmd == nil || !m.chat.pickerRestore || !strings.Contains(ansi.Strip(m.pickerBox()), "reading the closed sessions") {
		t.Fatal("r reads the closed sessions and says so while it does")
	}
	next, _ = m.Update(closedSessionsMsg{closed: []closedSession{
		{Name: "CyberExpert", Kept: "CyberExpert-20261118-091500", ClosedAt: 1795000000, Size: 3 << 20},
		{Name: "resident", Kept: "resident-20261117-080000", ClosedAt: 1794900000, Size: 512, Open: true}}})
	m = next.(emberModel)
	box := ansi.Strip(m.pickerBox())
	for _, want := range []string{"closed sessions:", "Enter restores", "CyberExpert · closed ", "3.0 MB", "a session of that name is open"} {
		if !strings.Contains(box, want) {
			t.Fatalf("the list shows %q:\n%s", want, box)
		}
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyDown})
	m = next.(emberModel)
	next, cmd = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	m = next.(emberModel)
	if cmd != nil || !m.chat.pickerRestore || !strings.Contains(m.msg, "is open") {
		t.Fatal("a closed session whose name is open again is not restored over it")
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyUp})
	m = next.(emberModel)
	next, cmd = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEnter})
	m = next.(emberModel)
	if cmd == nil || m.chat.pickerRestore || !m.chat.picker {
		t.Fatal("Enter restores the highlighted session and leaves the cards in view")
	}
	next, _ = m.chatKey(tea.KeyPressMsg{Code: 'r', Text: "r"})
	m = next.(emberModel)
	next, _ = m.chatKey(tea.KeyPressMsg{Code: tea.KeyEscape})
	m = next.(emberModel)
	if m.chat.pickerRestore || !m.chat.picker {
		t.Fatal("Esc goes back to the cards")
	}
	// a short terminal: the list takes the room of a card row, so the switcher is no taller than with its hint
	m.width, m.height = 100, 24
	m.sessionCards = []sessionCard{{name: "resident"}, {name: "a"}, {name: "b"}, {name: "c"}}
	plain := lipgloss.Height(m.pickerBox())
	m.chat.pickerRestore = true
	for i := 0; i < 5; i++ {
		m.chat.closed = append(m.chat.closed, closedSession{Name: fmt.Sprint("s", i), Kept: fmt.Sprint("s", i, "-1")})
	}
	if h := lipgloss.Height(m.pickerBox()); h > plain {
		t.Fatalf("the closed list makes the switcher taller on a short terminal: %d > %d", h, plain)
	}
	m.chat.pickerRestore = false
	next, _ = m.Update(residentDestroyedMsg{name: "research", kept: "/k/research-1"})
	if msg := next.(emberModel).msg; !strings.Contains(msg, "kept in /k/research-1") || !strings.Contains(msg, "r in the switcher restores it") {
		t.Fatalf("a close says where the session went and how to bring it back: %q", msg)
	}
}
