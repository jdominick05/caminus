// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"
	"github.com/charmbracelet/x/ansi"
)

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
