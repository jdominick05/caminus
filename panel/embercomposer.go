// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

// envcomposer.go: the composer's extras.
//   Ctrl+X Ctrl+E   the draft in $VISUAL / $EDITOR; it comes back when the editor closes
//   Ctrl+R          your earlier prompts that contain the draft, newest first; each press goes one further back
//   Ctrl+O          every line of every open card (cards stop at their last 40 lines otherwise)
//   Ctrl+Y          an open card's Markdown (looksLikeMarkdown) rendered or as its source
//   !cmd, !!cmd     runs cmd in the agent's account (!!: your own shell); a card in the chat, and the output goes with your next Enter message
//   @path           in a message, attaches that file from the agent's account (up to 64 KB), fenced
//   /NAME args      a custom command: ~/.config/caminus/commands/NAME.md, $ARGUMENTS replaced, sent as a message

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"syscall"
	"time"

	"charm.land/bubbles/v2/textarea"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
)

// composeBox is the compose box: the draft, shell mode and its queued outputs, history recall and search, and the
// slash and path menus over the draft.
type composeBox struct {
	shell                 bool // shell mode: "!" on an empty draft; Enter runs the line as the agent
	compose               textarea.Model
	hostShell             bool          // shell mode runs in your own shell on this machine (!!), not the agent's
	shellQueue            []queuedShell // the ! / !! outputs that go with your next message, in order (bangDone)
	clearedDraft          string        // the draft Ctrl+C / Ctrl+U cleared: the next Up brings it back first
	menuClosed            string        // the draft Esc closed the / or path menu on (it stays shut until it changes)
	chordAt               time.Time     // Ctrl+X pressed: Ctrl+E within 2 s opens $EDITOR
	histQuery             string        // Ctrl+R: the draft it searches for
	histIdx               int           // Ctrl+R: how far back it is
	slashIdx              int
	slashSel              int    // the slash menu's highlighted row
	recallIdx             int    // Up/Down history: 1 = your newest sent message; 0 = not recalling
	recallText            string // what the recall put in the draft (an edit ends the recall)
	slashFor              string // the draft slashSel belongs to (a new draft starts at the top)
	slashToken, slashText string
	pathIdx               int
	dirs                  map[string][]string // the agent's folders listed for @ / + completion
	dirsPending           map[string]bool
	pathPrefix, pathPick  string
	pathSel               int    // the path suggestions' highlighted row (arrows)
	pathSelFor            string // the token pathSel belongs to (a new token starts at its pick)
}

type editorDoneMsg struct {
	text string
	err  string
}

type bangDoneMsg struct {
	agent       string // the session it was run from, and that session's epoch (bangDone drops it in another)
	epoch       uint64
	cmd, output string
	err         string
	host        bool // run in your own shell (!!), not the agent's account
	truncated   bool // the output is its last bangOutputMax bytes
}

// queuedShell is a command's output waiting to go with your next message; id is its card's Seq, so a delivered
// message takes off exactly the outputs it carried.
type queuedShell struct {
	id   int
	text string
}

// composerKey handles the extras' keys before the composer's own; ok reports whether it took the key.
func (m emberModel) composerKey(msg tea.KeyPressMsg) (emberModel, tea.Cmd, bool) {
	k := msg.String()
	chord := m.chat.chordAt
	m.chat.chordAt = time.Time{}
	switch {
	case k == "ctrl+x":
		m.chat.chordAt = time.Now()
		m.msg = "Ctrl+X … (Ctrl+E edits the draft in $EDITOR)"
		return m, nil, true
	case k == "ctrl+e" && !chord.IsZero() && time.Since(chord) < 2*time.Second:
		cmd, err := m.openEditor()
		if err != "" {
			m.msg = err
			return m, nil, true
		}
		return m, cmd, true
	case k == "ctrl+r":
		return m.historyBack(), nil, true
	case k == "ctrl+o":
		return m.toggleLayout(), nil, true
	case k == "ctrl+y":
		return m.toggleMarkdownSource(), nil, true
	}
	if k != "ctrl+r" {
		m.chat.histQuery, m.chat.histIdx = "", 0
	}
	return m, nil, false
}

func editorCommand() string {
	for _, v := range []string{os.Getenv("VISUAL"), os.Getenv("EDITOR")} {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	for _, e := range []string{"nano", "vi"} {
		if _, err := exec.LookPath(e); err == nil {
			return e
		}
	}
	return ""
}

func (m emberModel) openEditor() (tea.Cmd, string) {
	editor := editorCommand()
	if editor == "" {
		return nil, "no editor: set $EDITOR"
	}
	f, err := os.CreateTemp("", "caminus-draft-*.md")
	if err != nil {
		return nil, "draft file: " + err.Error()
	}
	path := f.Name()
	_, _ = f.WriteString(m.chat.compose.Value())
	_ = f.Close()
	parts := strings.Fields(editor)
	c := exec.Command(parts[0], append(parts[1:], path)...)
	return tea.ExecProcess(c, func(err error) tea.Msg {
		defer os.Remove(path)
		if err != nil {
			return editorDoneMsg{err: "editor: " + err.Error()}
		}
		b, rerr := os.ReadFile(path)
		if rerr != nil {
			return editorDoneMsg{err: "draft file: " + rerr.Error()}
		}
		return editorDoneMsg{text: strings.TrimRight(string(b), "\n")}
	}), ""
}

// pastPrompts: what you sent (goals and messages), newest first, without repeats.
func (m emberModel) pastPrompts() []string {
	// what you typed comes first, as you typed it (@names, +files, a leading //); the events hold what was sent,
	// with names made plain and files inlined, so an event that is a sent form of a typed entry is left out
	typed := loadTyped(m.agentName)
	sentForm := map[string]bool{}
	var all []string
	for i := len(typed) - 1; i >= 0; i-- {
		all = append(all, typed[i])
		sentForm[sentShape(typed[i])] = true
	}
	for i := len(m.residentEvents) - 1; i >= 0; i-- {
		e := m.residentEvents[i]
		key := map[string]string{"goal_queued": "prompt", "user_message": "text"}[e.Kind]
		if key == "" {
			continue
		}
		if k, _ := e.Data["kind"].(string); k == "free" || k == "dream" {
			continue
		}
		if s, _ := e.Data[key].(string); strings.TrimSpace(s) != "" && !sentForm[sentShape(unexpand(s))] {
			all = append(all, retype(unexpand(s)))
		}
	}
	for i := len(m.resident.Goals) - 1; i >= 0; i-- {
		if p := m.resident.Goals[i].Prompt; !sentForm[sentShape(unexpand(p))] {
			all = append(all, retype(unexpand(p)))
		}
	}
	seen, out := map[string]bool{}, []string{}
	for _, s := range all {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

func (m emberModel) historyBack() emberModel {
	if m.chat.histIdx == 0 {
		m.chat.histQuery = m.chat.compose.Value()
	}
	q := strings.ToLower(strings.TrimSpace(m.chat.histQuery))
	var hits []string
	for _, p := range m.pastPrompts() {
		if q == "" || strings.Contains(strings.ToLower(p), q) {
			hits = append(hits, p)
		}
	}
	if len(hits) == 0 {
		m.msg = "no earlier prompt contains that"
		return m
	}
	i := m.chat.histIdx % len(hits)
	m.chat.compose.SetValue(hits[i])
	m.chat.histIdx = i + 1
	m.msg = fmt.Sprintf("history %d/%d · Ctrl+R further back · edit or Enter to send", i+1, len(hits))
	return m
}

// agentRun runs one shell command as the agent (caminus ember run -s), bounded to 30 seconds.
func agentRun(m emberModel, script string) (string, error) {
	if len(m.cli) == 0 {
		return "", fmt.Errorf("needs the caminus CLI (--cli)")
	}
	argv := append(append([]string{}, m.cli[1:]...), "ember", "run", "-s", script)
	c := exec.Command(m.cli[0], argv...)
	done := make(chan struct{})
	var out []byte
	var err error
	go func() { out, err = c.CombinedOutput(); close(done) }()
	select {
	case <-done:
	case <-time.After(30 * time.Second):
		if c.Process != nil {
			_ = c.Process.Kill()
		}
		<-done
		return string(out), fmt.Errorf("timed out after 30 s")
	}
	return string(out), err
}

// hostShellStyle is the host shell's colour: copper, apart from the agent shell's purple.
func hostShellStyle() lipgloss.Style { return lipgloss.NewStyle().Bold(true).Foreground(cOrange) }

// hostRun runs one command in your own shell on this machine ($SHELL -c, else sh), bounded to 30 seconds: the !!
// shell mode. It runs only from your keystrokes; the agent has no way to reach it.
func hostRun(script string) (string, error) {
	sh := os.Getenv("SHELL")
	if sh == "" {
		sh = "/bin/sh"
	}
	ctx, cancel := context.WithTimeout(context.Background(), hostRunLimit)
	defer cancel()
	c := exec.CommandContext(ctx, sh, "-c", script)
	// the shell and everything it starts are one process group, killed together at the limit; and the output is not
	// waited on past it (a backgrounded child kept the pipe open, so the result never came)
	c.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	c.Cancel = func() error { return syscall.Kill(-c.Process.Pid, syscall.SIGKILL) }
	c.WaitDelay = 2 * time.Second
	out, err := c.CombinedOutput()
	if ctx.Err() != nil {
		return string(out), fmt.Errorf("timed out after %s", hostRunLimit)
	}
	return string(out), err
}

// hostRunLimit bounds a !! command (a test shortens it).
var hostRunLimit = 30 * time.Second

func runHostBang(m emberModel, cmd string) tea.Cmd {
	agent, epoch := m.agentName, m.residentEpoch
	return func() tea.Msg {
		out, err := hostRun(cmd)
		return bangResult(agent, epoch, cmd, out, err, true)
	}
}

func runBang(m emberModel, cmd string) tea.Cmd {
	agent, epoch := m.agentName, m.residentEpoch
	return func() tea.Msg {
		out, err := agentRun(m, cmd)
		return bangResult(agent, epoch, cmd, out, err, false)
	}
}

// bangOutputMax is the most of a ! / !! command's output the panel keeps (its card shows it; the message takes less):
// its last 32 KB, and truncated says the start was cut.
const bangOutputMax = 32 * 1024

// bangResult is a finished command as bangDone takes it, tagged with the session it was run from: a result that
// lands after a switch belongs to that session, never to the one now open.
func bangResult(agent string, epoch uint64, cmd, out string, err error, host bool) bangDoneMsg {
	msg := bangDoneMsg{agent: agent, epoch: epoch, cmd: cmd, host: host}
	if len(out) > bangOutputMax {
		out, msg.truncated = out[len(out)-bangOutputMax:], true
	}
	msg.output = strings.TrimRight(out, "\n")
	if err != nil {
		msg.err = err.Error()
	}
	return msg
}

// bangDone puts the command and its output in the chat as its own card (eventBlock's "shell"), at the bottom where
// it can be read, and leaves the draft alone. The card is the panel's own event (a Seq below 0, never the
// resident's) and lasts as long as this chat's history; what reaches the agent is the same output, queued to go with
// your next message (shellAttachment; sendCompose sends it, Esc on an empty composer drops it). A result from another
// session (it finished after a switch) is dropped with a notice: its card and output belong to that agent, not this one.
func (m emberModel) bangDone(msg bangDoneMsg) emberModel {
	if msg.agent != m.agentName || msg.epoch != m.residentEpoch {
		m.msg = "`" + oneLine(msg.cmd) + "` finished in session " + msg.agent + " after you left it: its output is not shown or sent here"
		return m
	}
	m.chat.localSeq--
	data := map[string]any{"command": msg.cmd, "output": msg.output, "host": msg.host, "truncated": msg.truncated}
	if msg.err != "" {
		data["error"] = msg.err
	}
	m.residentEvents = append(m.residentEvents, residentEvent{Seq: m.chat.localSeq, Ts: float64(time.Now().Unix()),
		Goal: m.chat.target, Kind: "shell", Data: data})
	m.chat.shellQueue = append(m.chat.shellQueue, queuedShell{m.chat.localSeq, shellAttachment(msg)})
	m.msg = ""
	m.syncChat()
	m.chat.transcript.GotoBottom()
	return m
}

// The most of one command's output that goes with a message: its last lines, so a long build log cannot fill the
// agent's context (the card in the chat shows more: up to the last bangOutputMax bytes).
const shellAttachLines, shellAttachBytes = 200, 16 * 1024

// shellAttachment is a command's output as it goes with your next message: marked as a command you ran (in your own
// shell for !!, so the agent never takes it for its own account's), fenced, its tail when it is long, saying so. It is
// plain valid UTF-8 (colour codes stripped, a bad byte replaced): the resident decodes the message strictly, and one
// bad byte failed every send.
func shellAttachment(msg bangDoneMsg) string {
	clean := func(s string) string { return strings.ToValidUTF8(ansi.Strip(s), "\uFFFD") }
	cmd := clean(msg.cmd)
	head := "output of `! " + cmd + "` you ran in the agent's account:"
	if msg.host {
		head = "output of `!! " + cmd + "` you ran in your own shell on this machine (not the agent's account):"
	}
	out := strings.TrimRight(clean(msg.output), "\n")
	all := strings.Split(out, "\n")
	cut := 0
	if len(all) > shellAttachLines {
		cut, all = len(all)-shellAttachLines, all[len(all)-shellAttachLines:]
	}
	out = strings.Join(all, "\n")
	chopped := false
	for len(out) > shellAttachBytes { // whole lines off the front until it fits (a huge last line is cut by bytes)
		i := strings.IndexByte(out, '\n')
		if i < 0 || len(out)-i-1 < shellAttachBytes/2 {
			out, chopped = "…"+strings.ToValidUTF8(out[len(out)-shellAttachBytes:], ""), true
			break
		}
		out, cut = out[i+1:], cut+1
	}
	if cut > 0 || chopped || msg.truncated {
		head += fmt.Sprintf(" (cut to its last %d lines or %d KB", shellAttachLines, shellAttachBytes/1024)
		switch {
		case msg.truncated: // (the panel kept only its last 32 KB: how much came before is not known)
			head += fmt.Sprintf(": it printed more than %d KB, the start is left out", bangOutputMax/1024)
		case cut > 0:
			head += ": the first " + plural(cut, "line", "lines") + " left out"
		}
		head += ")"
	}
	block := head + "\n" + fenced("$ "+cmd+"\n"+out, "")
	if msg.err != "" {
		block += "\n(" + clean(msg.err) + ")"
	}
	return block
}

// expandAttachments: each +path's file (read as the agent, at most 64 KB, at most 8, never "..") goes with the message,
// its word marked "(attached)"; an @path is a plain path, sent without the mark. Relative paths are the agent's
// working folder's, as completion lists them.
func expandAttachments(m emberModel, text string) string {
	out, _ := expandAttachmentsChecked(m, text)
	return out
}

// expandAttachmentsChecked is expandAttachments with what could not be attached, in plain words ("work/nope.py: no
// such file", "work/data is a folder"): with any, the message is not sent and the draft stays.
func expandAttachmentsChecked(m emberModel, text string) (string, []string) {
	var problems []string
	var blocks []string
	base := m.agentCwdAbs()
	n := 0
	// only outside fenced blocks (a pasted diff's "+added" lines are text), and only a word that reads as a path: it
	// has a "/" or a "." ("+1 for that" is not a file)
	parts := strings.Split(text, "```")
	for k := 0; k < len(parts); k += 2 {
		parts[k] = attachRe.ReplaceAllStringFunc(parts[k], func(word string) string {
			g := attachRe.FindStringSubmatch(word)
			lead, p := g[1], g[2]
			// sentence punctuation after a path is not part of it ("see +notes.md." reads notes.md); "+1..." is a word
			whole := p
			p = strings.TrimRight(p, ".,;:!?")
			trail := whole[len(p):]
			if !strings.ContainsAny(p, "/.") {
				return word
			}
			if slices.Contains(strings.Split(p, "/"), "..") {
				problems = append(problems, p+": a path with .. is not attached")
				return word
			}
			if n >= 8 {
				problems = append(problems, p+": at most 8 files go with one message")
				return word
			}
			n++
			full := p
			if base != "" {
				full = resolveIn(m.resident.Home, base, p)
			}
			out, err := agentRun(m, "head -c 65536 -- "+shellQuote(full))
			if err != nil {
				why := "could not be read"
				switch low := strings.ToLower(out); {
				case strings.Contains(low, "no such file"):
					why = "no such file"
				case strings.Contains(low, "is a directory"):
					why = "is a folder (attach its files)"
				case strings.Contains(low, "permission denied"):
					why = "the agent may not read it"
				}
				problems = append(problems, p+": "+why)
				return lead + p
			}
			blocks = append(blocks, fmt.Sprintf("Attached %s:\n```\n%s\n```", p, strings.TrimRight(out, "\n")))
			return lead + p + " (attached)" + trail
		})
		// @ names a path (it reads as one: a / or a .); "@alice" is a word with its @
		parts[k] = nameRe.ReplaceAllStringFunc(parts[k], func(w string) string {
			g := nameRe.FindStringSubmatch(w)
			if strings.ContainsAny(g[2], "/.") {
				return g[1] + g[2]
			}
			return w
		})
	}
	text = strings.Join(parts, "```")
	if len(blocks) == 0 {
		return text, problems
	}
	return text + "\n\n" + strings.Join(blocks, "\n\n"), problems
}

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// customCommands: ~/.config/caminus/commands/*.md (or $XDG_CONFIG_HOME), name -> file.
func customCommands() map[string]string {
	dir := os.Getenv("XDG_CONFIG_HOME")
	if dir == "" {
		if h, err := os.UserHomeDir(); err == nil {
			dir = filepath.Join(h, ".config")
		}
	}
	out := map[string]string{}
	files, _ := filepath.Glob(filepath.Join(dir, "caminus", "commands", "*.md"))
	for _, f := range files {
		name := "/" + strings.TrimSuffix(filepath.Base(f), ".md")
		if regexp.MustCompile(`^/[a-z0-9][a-z0-9_-]{0,31}$`).MatchString(name) && !builtinCommand(name) {
			out[name] = f
		}
	}
	return out
}

func builtinCommand(name string) bool {
	for _, c := range slashCommands {
		if c.name == name {
			return true
		}
	}
	return false
}

func customNames() []string {
	var names []string
	for n := range customCommands() {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// expandCustom: the command file's text, $ARGUMENTS replaced (appended when the file does not use it).
func expandCustom(path, args string) (string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	body := strings.TrimSpace(string(b))
	if strings.HasPrefix(body, "---") { // a front-matter block (description: ...) is for people, not the agent
		if end := strings.Index(body[3:], "\n---"); end >= 0 {
			body = strings.TrimSpace(body[3+end+4:])
		}
	}
	if strings.Contains(body, "$ARGUMENTS") {
		return strings.ReplaceAll(body, "$ARGUMENTS", args), nil
	}
	if strings.TrimSpace(args) != "" {
		body += "\n\n" + args
	}
	return body, nil
}

// typedPath is where a session's typed history is kept (this machine, this user): what you typed, newest last.
func typedPath(agent string) string {
	if p := lastSessionPath(); p != "" && validBridgeName(agent) {
		return filepath.Join(filepath.Dir(p), "ember-typed-"+agent+".json")
	}
	return ""
}

func validBridgeName(s string) bool {
	if s == "" || len(s) > 64 {
		return false
	}
	for _, r := range s {
		if !(r == '-' || r == '_' || r == '.' || r >= '0' && r <= '9' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z') {
			return false
		}
	}
	return s != "." && s != ".."
}

// demoTyped is the typed history of a demo run: kept in memory (the demo never writes the human's state folder), so
// Up still brings back what Ctrl+C cleared there.
var demoTyped = map[string][]string{}

func loadTyped(agent string) []string {
	if demoMode {
		return append([]string(nil), demoTyped[agent]...)
	}
	var out []string
	if p := typedPath(agent); p != "" {
		if data, err := os.ReadFile(p); err == nil {
			_ = json.Unmarshal(data, &out)
		}
	}
	return out
}

// saveTyped adds what you typed to the session's history (the last 200 kept).
func saveTyped(agent, text string) {
	if strings.TrimSpace(text) == "" {
		return
	}
	all := loadTyped(agent)
	if len(all) > 0 && all[len(all)-1] == text {
		return
	}
	if demoMode {
		demoTyped[agent] = append(all, text)
		return
	}
	p := typedPath(agent)
	if p == "" {
		return
	}
	all = append(all, text)
	if len(all) > 200 {
		all = all[len(all)-200:]
	}
	if data, err := json.Marshal(all); err == nil && os.MkdirAll(filepath.Dir(p), 0o755) == nil {
		_ = os.WriteFile(p, data, 0o600)
	}
}

var attachedRe = regexp.MustCompile(`(^|\s)(\S+) \(attached\)`)

// unexpand undoes what sending did to a message: the attached files' blocks go, "PATH (attached)" is +PATH again.
func unexpand(s string) string {
	for _, cut := range []string{"\n\nAttached ", "\n\n[could not attach "} {
		if i := strings.Index(s, cut); i >= 0 {
			s = s[:i]
		}
	}
	return attachedRe.ReplaceAllString(s, "${1}+${2}")
}

// retype is a sent message as it must be typed to send it again: a leading / was typed as //.
func retype(s string) string {
	if strings.HasPrefix(strings.TrimSpace(s), "/") {
		return "/" + strings.TrimSpace(s)
	}
	return s
}

// sentShape is the form a typed entry arrives in (names plain, one slash of // dropped), to match it to its event.
func sentShape(s string) string {
	s = strings.TrimSpace(s)
	if strings.HasPrefix(s, "//") {
		s = s[1:]
	}
	return strings.TrimSpace(nameRe.ReplaceAllStringFunc(s, func(w string) string {
		g := nameRe.FindStringSubmatch(w)
		if strings.ContainsAny(g[2], "/.") {
			return g[1] + g[2]
		}
		return w
	}))
}

// typedFormOf is a sent message as it was typed: the newest typed entry it is the sent form of, else the message
// turned back (+path, a leading //).
func (m emberModel) typedFormOf(sent string) string {
	shape := sentShape(unexpand(sent))
	typed := loadTyped(m.agentName)
	for i := len(typed) - 1; i >= 0; i-- {
		if sentShape(typed[i]) == shape {
			return typed[i]
		}
	}
	return retype(unexpand(sent))
}

// Drafts that Ctrl+C or Ctrl+U cleared go into the typed history too (Up brings them back) but were never sent: they
// are remembered apart (the last 50) so the history says "your draft" for them, not "sent message".
var demoDrafts = map[string][]string{}

func draftsPath(agent string) string {
	if p := typedPath(agent); p != "" {
		return strings.TrimSuffix(p, ".json") + "-drafts.json"
	}
	return ""
}

func loadDrafts(agent string) []string {
	if demoMode {
		return demoDrafts[agent]
	}
	var out []string
	if p := draftsPath(agent); p != "" {
		if data, err := os.ReadFile(p); err == nil {
			_ = json.Unmarshal(data, &out)
		}
	}
	return out
}

func markDraft(agent, text string) {
	if strings.TrimSpace(text) == "" {
		return
	}
	all := append(loadDrafts(agent), text)
	if len(all) > 50 {
		all = all[len(all)-50:]
	}
	if demoMode {
		demoDrafts[agent] = all
		return
	}
	if p := draftsPath(agent); p != "" {
		if data, err := json.Marshal(all); err == nil && os.MkdirAll(filepath.Dir(p), 0o755) == nil {
			_ = os.WriteFile(p, data, 0o600)
		}
	}
}

func unmarkDraft(agent, text string) {
	all := loadDrafts(agent)
	keep := all[:0:0]
	for _, d := range all {
		if d != text {
			keep = append(keep, d)
		}
	}
	if len(keep) == len(all) {
		return
	}
	if demoMode {
		demoDrafts[agent] = keep
		return
	}
	if p := draftsPath(agent); p != "" {
		if data, err := json.Marshal(keep); err == nil {
			_ = os.WriteFile(p, data, 0o600)
		}
	}
}

func isDraft(agent, text string) bool {
	for _, d := range loadDrafts(agent) {
		if d == text {
			return true
		}
	}
	return false
}

type residentComposeResult struct {
	agent, id, err string
	note           string // the resident's remark on delivery (a stopped agent: it starts the goal at /start)
	epoch          uint64
	shells         []int // the queued shell outputs that went with the message, by id (delivered: they leave the queue)
}

// promptMark is the composer's prompt: the glyph on the first line, nothing on the lines under it (the editor pads
// them to the same width, so the text stays in one column).
func promptMark(info textarea.PromptInfo) string {
	if info.LineNumber == 0 {
		return g.user + " "
	}
	return ""
}

// shellMark is the prompt in shell mode.
func shellMark(info textarea.PromptInfo) string {
	if info.LineNumber == 0 {
		return "! "
	}
	return ""
}

// hostShellMark is the host shell's prompt: "!!", run as you on this machine.
func hostShellMark(info textarea.PromptInfo) string {
	if info.LineNumber == 0 {
		return "!! "
	}
	return ""
}

// setShell switches shell mode: the prompt, its colour and the placeholder say which mode the draft is in.
func (m *emberModel) setShell(on bool) {
	m.chat.shell = on
	if !on {
		m.chat.hostShell = false
	}
	if on && m.chat.hostShell {
		m.chat.compose.SetPromptFunc(3, hostShellMark)
	} else if on {
		m.chat.compose.SetPromptFunc(2, shellMark)
	} else {
		m.chat.compose.SetPromptFunc(2, promptMark)
	}
	m.chatStyles()
	m.chat.compose.Placeholder = m.composerHint()
}

// chatComposer is where the human types: the shell's composer box (shell.go), its top border saying which goal the
// draft goes to, the editor's one prompt mark on the first line, and a dim hint that says what Enter does now. The
// Tab completion hint rides above the draft, inside the same box.
func (m emberModel) chatComposer() string {
	if m.chat.question != nil && m.chat.questionArmed {
		return m.questionBox()
	}
	input := m.chat.compose.View()
	if (m.mode == "" || m.mode == "normal") && !m.chat.sending {
		value := strings.TrimRight(m.chat.compose.Value(), " ")
		if m.slashMenuOpen() {
			// the slash menu is its own box above the composer (slashMenu); a terminal too short for it gets the
			// names on one line inside the composer instead
			if m.slashMenu(max(18, m.width-2)) == "" {
				lines := slashMatches(value)
				if len(lines) > 4 {
					lines = lines[:4]
				}
				input = emberDim.Render(emberClip("Tab completes · "+strings.Join(lines, "  "), max(18, m.width-6))) + "\n" + input
			}
		} else if token, ok := pathToken(value); ok && m.pathMenu(max(18, m.width-2)) == "" {
			// The path so far is rendered in the inline-code role, then what Tab
			// can offer: directories in the navigation accent, files resting, and
			// the absence of any match in the failure color so a typo shows itself.
			hint := emberDim.Render("Tab completes · ") + emberCode.Render(token) // (it overwrote the draft, so it drew twice)
			if matches := m.pathMatches(token); len(matches) > 0 {
				lines := matches
				if len(lines) > 4 {
					lines = lines[:4]
				}
				for i, l := range lines {
					style := emberDim
					if strings.HasSuffix(l, "/") {
						style = emberTitle
					}
					if l == m.chat.pathPick && m.chat.pathIdx > 1 {
						style = emberSel
					}
					lines[i] = style.Render(l)
				}
				hint += emberDim.Render(" · " + strings.Join(lines, "  "))
			} else if _, abs, _ := m.pathDir(token); m.chat.dirs[abs] == nil && m.chat.dirsPending[abs] {
				hint += emberDim.Render(" listing the agent's folder…")
			} else {
				hint += emberCtxHot.Render(" no match")
			}
			input = emberClip(hint, max(18, m.width-6)) + "\n" + input
		}
	}
	box := composerBox(input, m.composerTitle(), max(18, m.width-2))
	if m.chat.shell {
		edge, st := cPurple, emberShell
		if m.chat.hostShell { // your own shell, not the agent's: its own colour, so the two never look alike
			edge, st = cOrange, hostShellStyle()
		}
		box = borderTitle(emberBorder.BorderForeground(edge).Padding(0, 1).Width(max(18, m.width-2)).Render(input),
			m.composerTitle(), st)
	}
	// a message (delivered, queued, an error) sits on the frame for a few seconds instead of a line of its own under
	// the status line, which appeared and went with every message
	if m.noticeShown() == "" || m.noticeLong() {
		return box // expired, or too long for the frame: it is drawn whole above the composer (chatBottom)
	}
	return borderNote(box, terminalText(m.msg, false), emberDim)
}

// composerTitle is what the composer's top border says: which goal a message goes to, or that it starts a new one.
// The old label's other facts (sending, a waiting question, browsing) keep their place there, shortened to a title.
func (m emberModel) composerTitle() string {
	title := "new goal"
	switch {
	case m.chat.hostShell:
		title = "host shell · runs as you, on this machine"
	case m.chat.shell:
		title = "shell · runs as the agent"
	case m.chat.sending:
		title = "sending…"
	case m.chat.question != nil:
		title = "question waiting · F2 answers"
	case !m.chat.newGoal:
		title = "to goal " + shortGoal(m.chat.target)
		if g := m.selectedResidentGoal(); g != nil && g.ID == m.chat.target && g.State == "completed" {
			title = "continue goal " + shortGoal(m.chat.target)
		}
	}
	if n := len(m.chat.shellQueue); n > 0 && !m.chat.shell { // (/steer goes without them: residentAction, not sendCompose)
		title += " · +" + plural(n, "shell output", "shell outputs") + " attached to your next message (not /steer)"
	}
	return title
}

// composerHint is the composer's placeholder: what Enter does with the draft now.
func (m emberModel) composerHint() string {
	if m.chat.hostShell {
		return "a command, run as you in your own shell · Enter runs it · Backspace leaves"
	}
	if m.chat.shell {
		return "a command, run in the agent's account · ! again: your own shell · Enter runs it · Backspace leaves"
	}
	if m.chat.newGoal {
		return "type a goal · Enter starts it · ! for shell mode · /help"
	}
	return "message the agent · Enter nudges · /steer redirects · ! for shell mode"
}

// recall is the shell's Up / Down history over what you sent (pastPrompts, newest first): Up on an empty draft brings
// back your last message, Up again goes further back, Down comes forward and past the newest leaves the draft empty.
// An edited draft is yours: the arrows then move the cursor. The first Up on an empty draft still pulls back a newest
// message the agent has not read yet (unsendLast); with none waiting it recalls.
func (m emberModel) recall(k string) (emberModel, bool) { return m.recallStep(k, false) }

// recallStep is recall; asked says the resident already answered that nothing is waiting to pull back.
func (m emberModel) recallStep(k string, asked bool) (emberModel, bool) {
	value := m.chat.compose.Value()
	recalling := m.chat.recallIdx > 0 && value == m.chat.recallText
	if !recalling && k == "up" && strings.TrimSpace(value) == "" && m.chat.clearedDraft != "" {
		// a draft Ctrl+C or Ctrl+U just cleared comes back first: Up went to the resident and pulled back (withdrew) a
		// sent message instead, and the draft was gone
		m.chat.compose.SetValue(m.chat.clearedDraft)
		m.chat.clearedDraft = ""
		m.msg = "your draft is back"
		return m, true
	}
	if !recalling {
		m.chat.recallIdx = 0
		if k == "down" || strings.TrimSpace(value) != "" {
			return m, false
		}
		if k == "up" && !asked && !m.chat.newGoal && m.chat.target != "" {
			// the resident knows whether your newest message is still unread: ask it to pull that back first; with
			// nothing waiting its answer recalls instead (unsendMsg)
			return m, false
		}
	}
	past := m.pastPrompts()
	i := m.chat.recallIdx
	if k == "up" {
		i++
	} else {
		i--
	}
	switch {
	case i < 1:
		m.chat.compose.SetValue("")
		m.chat.recallIdx, m.chat.recallText = 0, ""
		m.msg = ""
	case i > len(past):
		if len(past) == 0 {
			m.msg = "nothing sent yet"
		}
		return m, true
	default:
		m.chat.compose.SetValue(past[i-1])
		m.chat.compose.CursorEnd()
		m.chat.recallIdx, m.chat.recallText = i, past[i-1]
		what := "sent message"
		if isDraft(m.agentName, past[i-1]) { // a draft Ctrl+C or Ctrl+U cleared was never sent
			what = "your draft"
		}
		m.msg = fmt.Sprintf("%s %d of %d · ↑ older · ↓ newer · edit or Enter to send", what, i, len(past))
	}
	m.syncChat()
	return m, true
}

// slashMenuRows is how many commands the slash menu shows at once.
const slashMenuRows = 10

// slashMenuOpen: the draft is a command still being typed (a "/" token with more than one way to go on).
func (m emberModel) slashMenuOpen() bool {
	if !(m.mode == "" || m.mode == "normal") || m.chat.sending || !m.chat.compose.Focused() || m.chat.picker || m.menuDismissed() {
		return false
	}
	value := strings.TrimRight(m.chat.compose.Value(), " ")
	matches := slashMatches(value)
	return len(matches) > 0 && !(len(matches) == 1 && matches[0] == value)
}

// slashPick is the highlighted command for the current draft.
func (m emberModel) slashPick() (string, []string, int) {
	value := strings.TrimRight(m.chat.compose.Value(), " ")
	matches := slashMatches(value)
	if len(matches) == 0 {
		return "", nil, 0
	}
	sel := 0
	if m.chat.slashFor == value {
		sel = ((m.chat.slashSel % len(matches)) + len(matches)) % len(matches)
	}
	return matches[sel], matches, sel
}

// slashHint is a command's one-line description.
func slashHint(name string) string {
	for _, c := range slashCommands {
		if c.name == name {
			return c.hint
		}
	}
	return "custom command"
}

// slashMenu: the commands the draft can become, as a framed list above the composer: the name bold in a fixed
// column, what it does dim beside it, the highlighted row in the accent, a scrollbar when the list is longer than
// the box. Up / Down move, Tab or Enter takes the highlighted one.
func (m emberModel) slashMenu(w int) string {
	if !m.slashMenuOpen() {
		return ""
	}
	_, matches, sel := m.slashPick()
	return m.completionMenu(matches, slashHint, sel, w)
}

// pathMenu: the @path completions in the same framed list as the commands, folders marked as such; the highlight
// follows Tab's cycle.
func (m emberModel) pathMenu(w int) string {
	if !(m.mode == "" || m.mode == "normal") || m.chat.sending || !m.chat.compose.Focused() || m.chat.picker || m.slashMenuOpen() ||
		m.menuDismissed() {
		return ""
	}
	token, ok := pathToken(strings.TrimRight(m.chat.compose.Value(), " "))
	if !ok {
		return ""
	}
	matches := m.pathMatches(token)
	if len(matches) == 0 {
		return ""
	}
	sel := m.pathSelected(token, matches)
	hint := func(p string) string {
		if strings.HasSuffix(p, "/") {
			return "folder"
		}
		return "file"
	}
	return m.completionMenu(matches, hint, sel, w)
}

// completionMenu draws the list both completions share: one match or many, the same box.
func (m emberModel) completionMenu(matches []string, hintOf func(string) string, sel, w int) string {
	// the box takes at most a third of the terminal; on a terminal too small for two rows it stays shut (Tab still
	// cycles the names, and the composer names them on one line)
	if max(0, (m.height-12)/2) < 2 || len(matches) == 0 {
		return ""
	}
	rows := min(slashMenuRows, len(matches), (m.height-12)/2) // (three rows at 80x24 while five above stayed empty)
	top := 0
	if sel >= rows {
		top = sel - rows + 1
	}
	nameW := 0
	for _, n := range matches {
		nameW = max(nameW, ansi.StringWidth(n))
	}
	nameW = min(nameW+4, 26)
	inner := w - 4 // the border, and one space each side of the text
	scroll := len(matches) > rows
	textW := inner
	if scroll {
		textW = inner - 2
	}
	thumbAt, thumbLen := 0, rows
	if scroll {
		thumbLen = max(1, rows*rows/len(matches))
		thumbAt = (rows - thumbLen) * top / max(1, len(matches)-rows)
	}
	var lines []string
	for i := 0; i < rows; i++ {
		n := matches[top+i]
		name := lipgloss.NewStyle().Foreground(cText).Bold(true)
		desc := emberDim
		if top+i == sel {
			name = lipgloss.NewStyle().Foreground(cAccent).Bold(true)
			desc = lipgloss.NewStyle().Foreground(cText)
		}
		line := name.Render(n) + strings.Repeat(" ", max(1, nameW-ansi.StringWidth(n))) +
			desc.Render(emberClip(hintOf(n), max(1, textW-nameW)))
		line = emberClip(line, textW)
		line += strings.Repeat(" ", max(0, textW-ansi.StringWidth(line)))
		if scroll {
			bar := emberDim.Render("│")
			if i >= thumbAt && i < thumbAt+thumbLen {
				bar = lipgloss.NewStyle().Foreground(cAccent).Render("┃")
			}
			line += " " + bar
		}
		lines = append(lines, " "+line+" ")
	}
	return emberBorder.Render(strings.Join(lines, "\n"))
}

// slashMenuKey moves the menu's highlight or takes the highlighted command; false when the key is not the menu's.
func (m emberModel) slashMenuKey(k string) (emberModel, bool) {
	if !m.slashMenuOpen() {
		return m, false
	}
	value := strings.TrimRight(m.chat.compose.Value(), " ")
	pick, matches, sel := m.slashPick()
	switch k {
	case "up", "down":
		d := 1
		if k == "up" {
			d = -1
		}
		m.chat.slashFor, m.chat.slashSel = value, (sel+d+len(matches))%len(matches)
		return m, true
	case "tab", "enter":
		if k == "enter" && slices.Contains(matches, value) && pick == value {
			return m, false // a complete command runs
		}
		m.chat.compose.SetValue(pick + " ")
		m.chat.compose.CursorEnd()
		m.chat.slashFor, m.chat.slashSel = "", 0
		return m, true
	}
	return m, false
}

func (m emberModel) chatDraftKey(msg tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	if next, cmd, ok := m.composerKey(msg); ok {
		return next, cmd
	}
	k := msg.String()
	switch k {
	case "ctrl+c":
		// an unsent draft is not thrown away with the window: the first Ctrl+C clears it (Up brings it back), the
		// second quits
		if d := m.chat.compose.Value(); strings.TrimSpace(d) != "" && time.Since(m.chat.quitArmed) > 2*time.Second {
			saveTyped(m.agentName, d)
			markDraft(m.agentName, d)
			m.chat.clearedDraft = d
			m.chat.compose.Reset()
			m.chat.quitArmed = time.Now()
			m.msg = "draft cleared (Up brings it back) · Ctrl+C again quits"
			return m, nil
		}
		return m, tea.Quit
	case "ctrl+p":
		m.chat.picker, m.chat.pickerSel, m.chat.pickerRestore = true, 0, false
		m.chat.compose.Blur()
		return m, residentSessions(m)
	case "ctrl+g":
		m.chat.goals, m.chat.goalsSel, m.chat.goalsDetail = true, 0, false
		m.chat.compose.Blur()
		return m, nil
	case "tab", "shift+tab":
		if next, done := m.slashMenuKey("tab"); done && k == "tab" {
			next.syncChat()
			return next, nil
		}
		if next, done := m.cycleSlash(); done {
			return next, nil
		}
		if next, done := m.cyclePath(); done {
			return next, nil
		}
		if k == "tab" { // no completion under way: a waiting request comes back where you type (the draft is kept)
			if next, ok := m.reopenPrompt(); ok {
				return next, nil
			}
		}
		if k == "shift+tab" { // no completion under way: Shift+Tab opens the session switcher (Ctrl+P does too)
			m.chat.picker, m.chat.pickerSel, m.chat.pickerRestore = true, 0, false
			m.chat.compose.Blur()
			return m, residentSessions(m)
		}
		return m, nil // the chat is the only screen: Tab completes and does nothing else
	case "pgup":
		// an expanded goal taller than its half of the screen scrolls first; one that fits does not take the key
		if m.headShown() && m.scrollHead(-m.headRows()) {
			return m, nil
		}
		if m.liveBoxShown() {
			m.scrollLive(-m.liveHeight())
			return m, nil
		}
		m.chat.transcript.PageUp()
		return m, nil
	case "pgdown":
		if m.headShown() && m.scrollHead(m.headRows()) {
			return m, nil
		}
		if m.liveBoxShown() {
			m.scrollLive(m.liveHeight())
			return m, nil
		}
		m.chat.transcript.PageDown()
		return m, nil
	case "ctrl+u":
		// the whole draft (the editor's Ctrl+U cleared one line of a many-line draft: a command's output stayed, and
		// the next !cmd was sent with it as a message)
		if strings.Contains(m.chat.compose.Value(), "\n") {
			saveTyped(m.agentName, m.chat.compose.Value())
			markDraft(m.agentName, m.chat.compose.Value())
			m.chat.clearedDraft = m.chat.compose.Value()
			m.chat.compose.Reset()
			m.msg = "draft cleared (Up brings it back)"
			return m, nil
		}
	case "home", "end":
		if m.chat.compose.Value() != "" {
			break // (in a draft, Home and End move the cursor)
		}
		if k == "home" {
			m.chat.transcript.GotoTop()
		} else {
			m.chat.transcript.GotoBottom()
			m.chat.live.hold = false
		}
		return m, nil
	case "ctrl+l", "ctrl+end":
		m.chat.transcript.GotoBottom()
		m.chat.live.hold = false // follow the live tail again too
		return m, nil
	case "ctrl+t":
		// Hold the live window where it is while the reply keeps arriving.
		m.chat.live.hold = !m.chat.live.hold && m.liveBoxShown() // (a wide terminal has no box to hold)
		if !m.chat.live.hold {
			m.chat.live.top = 0 // following recomputes the tail from the body length
		}
		return m, nil
	case "alt+up":
		m.scrollLive(-3)
		return m, nil
	case "alt+down":
		m.scrollLive(3)
		return m, nil
	case "alt+g":
		return m.toggleHead()
	case "esc":
		if m.headShown() { // the goal opened under the title closes first: it was the last thing opened
			m.collapseHead()
			return m, nil
		}
		if m.chat.shell && m.chat.compose.Value() == "" { // out of shell mode
			m.setShell(false)
			return m, nil
		}
		if !m.menuDismissed() && (m.slashMenuOpen() || m.pathMenu(m.width) != "") {
			m.chat.menuClosed = m.chat.compose.Value() // the menu closes; the text stays (typing opens it again)
			return m, nil
		}
		// Esc while the agent waits on a reply interrupts that turn only; the next message steers. Not only once text
		// streams: a long prompt read or a paid model's thinking shows nothing for a while, and the call (and the
		// server's work on it) is just as live then. The resident queues it only while a call is out. Leaving
		// "new goal" mode comes first: the call is now live for its whole length, and that Esc means "back".
		if m.chat.forceNew && m.chat.prevTarget != "" { // out of "new goal", back to the goal you were talking to
			m.chat.target, m.chat.newGoal, m.chat.forceNew = m.chat.prevTarget, false, false
			m.chat.prevTarget = ""
			m.msg = "back to goal " + shortGoal(m.chat.target)
			return m, nil
		}
		if goal := m.interruptibleGoal(); goal != "" {
			m.msg = "interrupting the turn…" // (Esc is the stop key: the ! outputs waiting stay, for the message after it)
			return m, interruptTurn(m, goal)
		}
		// with nothing running, Esc on an empty composer drops the ! outputs waiting to go with your next message; not
		// while a message is on its way (it carries them: "dropped" would be untrue)
		if len(m.chat.shellQueue) > 0 && strings.TrimSpace(m.chat.compose.Value()) == "" && !m.chat.sending {
			m.msg = plural(len(m.chat.shellQueue), "shell output", "shell outputs") +
				" dropped: not sent with your next message (the cards stay; while the agent works, Esc interrupts first)"
			m.chat.shellQueue = nil
			return m, nil
		}
		return m, nil // (idle, Esc does nothing else: PgUp/PgDn and the wheel scroll)
	case "up", "down":
		if next, done := m.slashMenuKey(k); done {
			return next, nil
		}
		if next, done := m.pathMenuKey(k); done {
			return next, nil
		}
		if next, done := m.recall(k); done {
			return next, nil
		}
		if k == "down" {
			break
		}
		if strings.TrimSpace(m.chat.compose.Value()) == "" && !m.chat.newGoal && m.chat.target != "" {
			// ↑ on an empty composer pulls back your newest message the agent has not read yet
			return m, unsendLast(m, m.chat.target)
		}
	case "ctrl+n":
		if !m.chat.sending {
			// the draft stays (it becomes the new goal's text); Esc goes back to the goal you were talking to
			if m.chat.target != "" {
				m.chat.prevTarget = m.chat.target
			}
			m.chat.newGoal = true
			m.chat.forceNew = true
			m.chat.target = ""
			m.msg = "new goal · Esc goes back"
			return m, m.chat.compose.Focus()
		}
		return m, nil
	}
	if !m.chat.compose.Focused() {
		// (no browse mode any more: a composer left unfocused takes the key back to typing)
		return m, m.chat.compose.Focus()
	}
	if m.chat.sending {
		return m, nil
	}
	// Shell mode, as in Claude Code: "!" on an empty draft switches the composer to commands run in the agent's
	// account (its files, its rights: what it sees), shown by a "!" prompt; Backspace on an empty line or Esc leaves.
	if k == "!" && m.chat.compose.Value() == "" && !m.chat.shell {
		m.setShell(true)
		return m, nil
	}
	// "!" again on the empty agent shell: the host shell, your own account on this machine (!! as in a terminal)
	if k == "!" && m.chat.compose.Value() == "" && m.chat.shell && !m.chat.hostShell {
		m.chat.hostShell = true
		m.setShell(true)
		return m, nil
	}
	if m.chat.shell && m.chat.compose.Value() == "" && (k == "backspace" || k == "esc") {
		m.setShell(false)
		return m, nil
	}
	if m.chat.shell && k == "enter" {
		cmd := strings.TrimSpace(m.chat.compose.Value())
		if cmd == "" {
			return m, nil
		}
		host := m.chat.hostShell
		saveTyped(m.agentName, map[bool]string{true: "!!", false: "!"}[host]+cmd) // (Up brings the command back)
		m.chat.compose.Reset()
		m.setShell(false)
		if host {
			m.msg = "running in your shell…"
			return m, runHostBang(m, cmd)
		}
		m.msg = "running in the agent's account…"
		return m, runBang(m, cmd)
	}
	switch k {
	case "enter":
		if next, done := m.slashMenuKey("enter"); done {
			next.syncChat()
			return next, nil
		}
		if next, done := m.pathMenuKey("enter"); done {
			return next, nil
		}
		return m.submitCompose()
	case "alt+enter", "shift+enter":
		m.chat.compose.InsertString("\n")
		return m, nil
	}
	return m.chatUpdate(msg)
}

func (m emberModel) submitCompose() (tea.Model, tea.Cmd) {
	text := m.chat.compose.Value()
	trimmed := strings.TrimSpace(text)
	if trimmed == "" || m.chat.sending {
		return m, nil
	}
	// A leading // sends the rest as a message, so a goal about /etc or /tmp is not taken for a command.
	if strings.HasPrefix(trimmed, "//") {
		saveTyped(m.agentName, trimmed) // (history gives back what you typed, // included)
		unmarkDraft(m.agentName, trimmed)
		m.chat.clearedDraft = ""
		return m.sendCompose(strings.TrimPrefix(trimmed, "/"))
	}
	if strings.HasPrefix(trimmed, "/") {
		return m.chatSlash(trimmed)
	}
	if strings.HasPrefix(trimmed, "!!") && len(strings.TrimSpace(trimmed[2:])) > 0 {
		// your own shell, as typed in !! mode (a recalled !!cmd ran in the agent's account with a stray !)
		saveTyped(m.agentName, trimmed)
		m.chat.compose.Reset() // (the command and its output go to the chat: bangDone)
		m.msg = "running in your shell…"
		return m, runHostBang(m, strings.TrimSpace(trimmed[2:]))
	}
	if strings.HasPrefix(trimmed, "!") && len(trimmed) > 1 {
		saveTyped(m.agentName, trimmed)
		m.chat.compose.Reset()
		m.msg = "running in the agent's account…"
		return m, runBang(m, strings.TrimSpace(trimmed[1:]))
	}
	saveTyped(m.agentName, text)
	unmarkDraft(m.agentName, text) // (a cleared draft sent later is a sent message)
	m.chat.clearedDraft = ""       // (Up after a send is the history again, newest first: an old cleared draft came first)
	return m.sendCompose(text)
}

func (m emberModel) sendCompose(text string) (tea.Model, tea.Cmd) {
	args := []string{"send", m.agentName, "--stdin", "--json"}
	if !m.chat.newGoal {
		args = append(args, "--goal-id", m.chat.target, "--continue")
	}
	name, epoch := m.agentName, m.residentEpoch
	shells := slices.Clone(m.chat.shellQueue) // the ! outputs since the last message go with this one, after your words
	m.chat.sending = true
	return m, func() tea.Msg {
		if strings.ContainsAny(text, "@+") { // (it checked only "@": a message with only +path attached nothing)
			var problems []string
			text, problems = expandAttachmentsChecked(m, text) // +path: the file, read as the agent, goes with the message
			if len(problems) > 0 {                             // nothing is sent; the draft stays to fix
				return residentComposeResult{agent: name, epoch: epoch, err: "not sent: " + strings.Join(problems, " · ")}
			}
		}
		if len(shells) > 0 { // (after the +path expansion: a path in a command's output is not attached)
			text = strings.TrimRight(text, "\n")
			for _, q := range shells {
				text += "\n\n" + q.text
			}
		}
		out, err := runResident(residentCommand(m, args, text))
		if err != nil {
			return residentComposeResult{agent: name, epoch: epoch, err: strings.TrimSpace(string(out)) + ": " + err.Error()}
		}
		var reply struct {
			ID   string `json:"id"`
			Note string `json:"note"`
		}
		if err = json.Unmarshal(out, &reply); err != nil || reply.ID == "" {
			return residentComposeResult{agent: name, epoch: epoch, err: "Unrecognized delivery response; draft retained. Inspect /goals before retrying."}
		}
		var ids []int
		for _, q := range shells {
			ids = append(ids, q.id)
		}
		return residentComposeResult{agent: name, epoch: epoch, id: reply.ID, note: reply.Note, shells: ids}
	}
}

func (m emberModel) finishCompose(msg residentComposeResult) (tea.Model, tea.Cmd) {
	if msg.agent != m.agentName || msg.epoch != m.residentEpoch {
		return m, nil
	}
	m.chat.sending = false
	if msg.err != "" {
		m.msg = msg.err
		return m, nil
	}
	m.chat.compose.Reset()
	m.chat.shellQueue = slices.DeleteFunc(m.chat.shellQueue, func(q queuedShell) bool { // (a run while it was sent waits)
		return slices.Contains(msg.shells, q.id)
	})
	m.chat.forceNew = false
	m.chat.target, m.chat.selectID, m.chat.newGoal = msg.id, msg.id, false
	m.msg = "Delivered to goal " + shortGoal(msg.id)
	if msg.note != "" {
		m.msg += " · " + residentText(msg.note)
	}
	m.chat.transcript.GotoBottom()
	return m, residentRefresh(m)
}

// slashMatches returns the commands whose name the draft token still prefixes.
// An exact command stays listed so repeated Tab can cycle across the longer
// names sharing its prefix; arguments or a multiline draft get nothing.
func slashMatches(draft string) []string {
	if draft == "" || !strings.HasPrefix(draft, "/") {
		return nil
	}
	if strings.ContainsAny(draft, " \n") {
		return nil
	}
	var out []string
	for _, c := range slashCommands {
		if strings.HasPrefix(c.name, draft) {
			out = append(out, c.name)
		}
	}
	for _, n := range customNames() {
		if strings.HasPrefix(n, draft) {
			out = append(out, n)
		}
	}
	slices.Sort(out) // the menu reads A to Z
	return slices.Compact(out)
}

// cyclePath completes the trailing path token on Tab. The first Tab takes the
// best match; later Tabs cycle the rest of that list; taking a directory puts
// its separator on the draft, so the next Tab walks into it. A token that
// already names exactly one thing leaves Tab free. picks state (pathPrefix,
// pathPick, pathIdx) survives only while the token is untouched.
func (m emberModel) cyclePath() (tea.Model, bool) {
	value := m.chat.compose.Value()
	token, ok := pathToken(value)
	if !ok {
		return m, false
	}
	prefix, idx := token, 0
	switch {
	case token == m.chat.pathPick && strings.HasSuffix(token, "/"):
		prefix, idx = token, 0
		m.chat.pathIdx = 0
	case token == m.chat.pathPrefix || token == m.chat.pathPick:
		// pathIdx already points at the next pick of the running cycle.
		prefix, idx = m.chat.pathPrefix, m.chat.pathIdx
	}
	matches := m.pathMatches(prefix)
	if len(matches) == 0 {
		return m, false
	}
	if len(matches) == 1 && matches[0] == token {
		return m, false
	}
	pick := matches[idx%len(matches)]
	m.chat.pathIdx = idx + 1
	m.chat.pathPrefix = prefix
	m.chat.pathPick = pick
	m.chat.compose.SetValue(value[:len(value)-len(token)] + pick)
	return m, true
}

// cycleSlash completes the draft to the next matching command on Tab without
// altering what the user has typed beyond the command token. Tab cycles across
// every command sharing the originally typed prefix (so /s can reach /start and
// /stop); an exact, unique token leaves Tab free for the page navigation.
func (m emberModel) cycleSlash() (tea.Model, bool) {
	value := m.chat.compose.Value()
	trimmed := strings.TrimRight(value, " ")
	token := trimmed
	if trimmed == m.chat.slashText || trimmed == m.chat.slashToken {
		token = m.chat.slashToken // continue an in-progress cycle over the original prefix
	} else {
		m.chat.slashIdx = 0
	}
	matches := slashMatches(token)
	if len(matches) == 0 {
		return m, false
	}
	pick := matches[m.chat.slashIdx%len(matches)]
	m.chat.slashIdx++
	m.chat.slashToken = token
	m.chat.slashText = pick
	if pick == trimmed {
		return m, false
	}
	m.chat.compose.SetValue(pick + " ")
	return m, true
}

// menuDismissed: Esc closed the completion menu on this very draft.
func (m emberModel) menuDismissed() bool {
	return m.chat.menuClosed != "" && m.chat.menuClosed == m.chat.compose.Value()
}

// pathSelected is the path suggestions' highlighted row: the arrows' choice for this token, else Tab's pick.
func (m emberModel) pathSelected(token string, matches []string) int {
	if m.chat.pathSelFor == token && len(matches) > 0 {
		return ((m.chat.pathSel % len(matches)) + len(matches)) % len(matches)
	}
	return max(0, slices.Index(matches, m.chat.pathPick))
}

// pathMenuKey: while the path suggestions show, Up and Down move their highlight (the draft is untouched) and Enter
// takes the highlighted path into the draft (a folder then shows what it holds). Only Tab worked before.
func (m emberModel) pathMenuKey(k string) (emberModel, bool) {
	if m.pathMenu(max(18, m.width-2)) == "" {
		return m, false
	}
	value := strings.TrimRight(m.chat.compose.Value(), " ")
	token, _ := pathToken(value)
	matches := m.pathMatches(token)
	sel := m.pathSelected(token, matches)
	switch k {
	case "up", "down":
		d := 1
		if k == "up" {
			d = -1
		}
		m.chat.pathSelFor, m.chat.pathSel = token, (sel+d+len(matches))%len(matches)
		return m, true
	case "enter":
		pick := matches[sel]
		if pick == token {
			return m, false // already complete: Enter sends
		}
		m.chat.compose.SetValue(value[:len(value)-len(token)] + pick)
		m.chat.compose.CursorEnd()
		m.chat.pathPrefix, m.chat.pathPick, m.chat.pathIdx = pick, pick, 0
		m.chat.pathSelFor = ""
		return m, true
	}
	return m, false
}
