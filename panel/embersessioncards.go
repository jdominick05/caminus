// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

// embersessioncards.go: the session switcher (Ctrl+P, /sessions): one card per session with what the status line and
// the side pane already know about it (its goal, how long it has worked on it, what it cost, its model and speed, its
// GitHub account), arrows to move, Enter or a click to switch, Esc to go back. Nothing else on the screen.

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
)

// sessionCard is one session's card, read from `agent status` and `agent github status` (the same data the chat's
// status line and side pane show for the session in view).
type sessionCard struct {
	name, status, goal, model, github string
	goalID                            string   // the goal the card shows
	active                            []string // every goal still running, queued, paused or waiting: destroy cancels each
	aimed                             bool     // the goal was redirected: the card shows what it works toward now
	workingS, spendGoal, spendToday   float64
	speed                             replySpeed
	ctxUsed, ctx                      int
	lastTS                            float64
	workers                           []residentWorker // the delegate children, when the session has any
}

// workersRow is what the card says about delegation (#342): the children running, and what they spent of their caps.
// An empty string when there is nothing to say, the way an older resident's status reads. The cap counts money and
// the OpenCode plan's allowance, so the row shows the sum (a Go turn costs $0 of money).
func workersRow(ws []residentWorker) string {
	if len(ws) == 0 {
		return ""
	}
	// Every child the card lists, not only the running ones: a finished child's spend vanished from the row the
	// moment it stopped, so the total the card showed moved backwards while the children below it still read
	// theirs (#384 review). The label counts the running ones; the money is all of them.
	// The cap is the running children's: a finished child's cap is not a limit anything is still under, and the
	// store returns at most 20 rows, so summing every row's cap drifted upward over a session with no children
	// running and named a "$Y" the parent could never spend (#384 review).
	// The spend is the listed children's, not the session's lifetime: store.workers() keeps the newest 20 rows, so a
	// session with more children shows its newest 20 and their sum (#384 review follow-up). A full list says so on
	// the row, because otherwise the total reads as the session's and quietly stops growing at the 20th child.
	listed := ""
	if len(ws) >= 20 {
		listed = " · newest 20 listed"
	}
	running, spent, cap := 0, 0.0, 0.0
	for _, w := range ws {
		spent += w.SpendUSD + w.AllowanceUSD
		if w.Running {
			running++
			cap += w.CapUSD
		}
	}
	if running > 0 {
		return fmt.Sprintf("%s · $%.4f of $%.2f%s", plural(running, "child", "children"), spent, cap, listed)
	}
	// Running children sort first, then newest first: the first non-running entry is the newest finished child.
	w := ws[0]
	for _, c := range ws {
		if !c.Running {
			w = c
			break
		}
	}
	out := w.Outcome
	if out == "" {
		out = "done"
	}
	// The money is every listed child's spend, like the running row above, and the label says so: the previous
	// "last completed $x" printed only the newest finished child's spend inside a phrase that read like a total,
	// so one label meant two quantities (#384 review).
	return fmt.Sprintf("no children running · $%.4f spent · last %s%s", spent, out, listed)
}

// workersLines is one line per child for the session card (#342 full): what it may do, the goal it was given, the
// steps and spend it used of its caps, and for a writing child the worktree branch it changes. Running children
// come first (the status sorts them so); the card shows at most `room` of them and says how many more there are.
// An older resident sends no permissions, and the line then says "child" rather than guessing read-only.
func workersLines(ws []residentWorker, room int) []string {
	if len(ws) == 0 || room <= 0 {
		return nil
	}
	out := make([]string, 0, min(len(ws), room))
	for i, w := range ws {
		if i == room {
			out = append(out, fmt.Sprintf("+%d more children", len(ws)-room))
			break
		}
		what := w.Permissions
		if what == "" {
			what = "child"
		}
		if w.Branch != "" {
			what += " " + w.Branch
		}
		state := w.Outcome
		if w.Running {
			state = "running"
		} else if state == "" {
			state = "done"
		}
		steps := ""
		if w.Steps > 0 {
			steps = fmt.Sprintf(" · %d steps", w.Steps)
		}
		goal := w.Goal
		if goal == "" {
			goal = w.Child
		}
		out = append(out, fmt.Sprintf("%s · %s · %s%s · $%.4f of $%.2f", what, state, goal, steps,
			w.SpendUSD+w.AllowanceUSD, w.CapUSD))
	}
	return out
}

const cardW = 46 // a card's width with its frame: two fit a 100-column terminal, three a 140

// cardWidth is a card's width at terminal width w: cardW, narrower on a small terminal.
func cardWidth(w int) int { return max(20, min(cardW, w-2)) }

// loadSessionCard reads one session's card; a session that cannot be read still gets a card with its name.
func loadSessionCard(m emberModel, name string) sessionCard {
	c := sessionCard{name: name, status: "unknown"}
	out, err := runResident(residentCommand(m, []string{"status", name, "--json"}, ""))
	var st struct {
		residentStatus                   // the status line's own reading (its speed among it)
		Aims           map[string]string `json:"aims"`
	}
	if err != nil || json.Unmarshal(out, &st) != nil {
		return c
	}
	c.model, c.spendToday, c.ctx, c.ctxUsed = withEffort(st.Model, st.Effort), st.SpendToday, st.Context, st.ContextUsed
	c.workers = st.Workers
	c.speed = st.speed()
	c.status = "listening" // (the word the header uses for the same state)
	if !st.DaemonAlive {
		c.status = "stopped"
	}
	for _, x := range st.Goals {
		if x.State == "queued" || x.State == "working" || x.State == "paused" || strings.HasPrefix(x.State, "waiting") {
			c.active = append(c.active, x.ID)
		}
	}
	if len(st.Goals) > 0 {
		g := st.Goals[0] // the newest, unless one is running or waiting
		for _, x := range st.Goals {
			if (x.State == "working" || x.State == "queued" || strings.HasPrefix(x.State, "waiting")) && x.shownState() != "parked" {
				g = x
				break
			}
		}
		c.goal, c.goalID, c.spendGoal, c.lastTS = g.Prompt, g.ID, st.SpendGoals[g.ID], g.Updated
		if aim := st.Aims[g.ID]; aim != "" { // the header's rule: a redirect after a done check
			c.goal, c.aimed = aim, true
		}
		switch {
		case !st.DaemonAlive:
		case g.shownState() == "parked":
			c.status = "parked"
		case g.State == "working" || g.State == "queued":
			c.status = "working"
			c.workingS = float64(time.Now().Unix()) - g.Created
		case strings.HasPrefix(g.State, "waiting"):
			c.status = "waiting"
		}
		if c.status != "working" && g.Updated > g.Created {
			c.workingS = g.Updated - g.Created
		}
	}
	if out, err := runResident(residentCommand(m, []string{"github", name, "status", "--json"}, "")); err == nil {
		var gh struct {
			Login string `json:"login"`
		}
		if json.Unmarshal(out, &gh) == nil {
			c.github = gh.Login
		}
	}
	return c
}

func shortDur(s float64) string {
	d := time.Duration(max(0, s)) * time.Second
	switch {
	case d >= time.Hour:
		return fmt.Sprintf("%dh %02dm", int(d.Hours()), int(d.Minutes())%60)
	case d >= time.Minute:
		return fmt.Sprintf("%dm", int(d.Minutes()))
	}
	return fmt.Sprintf("%ds", int(d.Seconds()))
}

func shortTokens(n int) string {
	if n >= 1_000_000 {
		return fmt.Sprintf("%.0fM", float64(n)/1e6)
	}
	if n >= 1000 {
		return fmt.Sprintf("%dK", n/1000)
	}
	return fmt.Sprint(n)
}

// cardCols is how many cards a row holds at width w.
func cardCols(w int) int { return max(1, (w-2)/(cardWidth(w)+1)) }

// sessionCardView draws one card: the session's name and state on the frame, then its goal and numbers.
func (m emberModel) sessionCardView(c sessionCard, selected bool, cw int) []string {
	surface, border := overlayColors()
	seq := bgSeq(surface)
	edge := lipgloss.NewStyle().Foreground(cDim)
	if selected {
		edge = lipgloss.NewStyle().Foreground(lipgloss.Color(border)).Bold(true)
	}
	inner := cw - 2
	dot := map[string]string{"working": emberBusy.Render("● working"), "waiting": emberWarn.Render("● waiting"),
		"listening": emberDim.Render("○ listening"), "parked": emberWarn.Render("◷ parked"),
		"stopped": emberDim.Render("○ stopped")}[c.status]
	if dot == "" {
		dot = emberDim.Render("? " + c.status)
	}
	name := lipgloss.NewStyle().Foreground(cText).Bold(true).Render(emberClip(residentText(c.name), inner-14))
	title := " " + name + " " + dot + " "
	top := edge.Render("╭─") + title + edge.Render(strings.Repeat("─", max(0, inner-1-ansi.StringWidth(title)))+"╮")
	goal := oneLine(residentText(c.goal))
	if c.aimed {
		goal = "↪ " + goal
	}
	if c.goal == "" {
		goal = "no goal yet"
	}
	worked := "worked " // (the word follows the state: an idle card's time is over)
	if c.status == "working" {
		worked = "working "
	}
	speed := c.speed.short(true) // (a card has no room for both speeds: the write speed)
	if speed == "" {
		speed = "–"
	}
	gh := "no GitHub account"
	if c.github != "" {
		gh = "GitHub " + c.github
	}
	ctx := ""
	switch {
	case c.ctx > 0:
		ctx = " · " + shortTokens(c.ctxUsed) + "/" + shortTokens(c.ctx)
	case c.ctxUsed > 0:
		ctx = " · " + shortTokens(c.ctxUsed) // (an unknown window: the tokens in use alone, as the status line shows them)
	}
	rows := []string{
		lipgloss.NewStyle().Foreground(cText).Render(emberClip(goal, inner-2)),
		emberDim.Render(emberClip(worked+shortDur(c.workingS)+fmt.Sprintf(" · $%.2f on this goal", c.spendGoal), inner-2)),
		emberDim.Render(emberClip(residentText(c.model)+" · "+speed+ctx, inner-2)),
		emberDim.Render(emberClip(residentText(gh), inner-2)),
		emberDim.Render(emberClip(fmt.Sprintf("$%.2f today in this session", c.spendToday), inner-2)),
	}
	if w := workersRow(c.workers); w != "" { // (#342) only when the session has children
		rows = append(rows, emberDim.Render(emberClip(residentText(w), inner-2)))
		for _, line := range workersLines(c.workers, 3) { // (#342 full) a line per child, three at most
			rows = append(rows, emberDim.Render(emberClip(residentText(line), inner-2)))
		}
	}
	out := []string{top}
	for _, r := range rows {
		cell := " " + r
		out = append(out, edge.Render("│")+seq+replate(cell, seq)+strings.Repeat(" ", max(0, inner-ansi.StringWidth(cell)))+"\x1b[m"+edge.Render("│"))
	}
	return append(out, edge.Render("╰"+strings.Repeat("─", inner)+"╯"))
}

// switcherCards are the cards in order: the sessions found, the one in view when none were read yet.
func (m emberModel) switcherCards() []sessionCard {
	var out []sessionCard // one per session name, its card when loaded (a name alone while it loads)
	if len(m.sessionNames) == 0 {
		out = append(out, m.sessionCards...)
	}
	for _, n := range m.sessionNames {
		c := sessionCard{name: n, status: "loading"}
		for _, have := range m.sessionCards {
			if have.name == n {
				c = have
			}
		}
		out = append(out, c)
	}
	if len(out) == 0 {
		out = []sessionCard{{name: m.agentName, status: "unknown"}}
	}
	for i := range out {
		if out[i].name == m.agentName && out[i].status != "loading" { // the session in view: the status bar's live speed
			out[i].speed = m.resident.speed()
		}
	}
	return out
}

// cardCount is the cards plus the last one, "+ new session".
func (m emberModel) cardCount() int { return len(m.switcherCards()) + 1 }

// newSessionCard is the last card: Enter or a click on it asks for the new session's name.
func (m emberModel) newSessionCard(selected bool, cw int) []string {
	edge := lipgloss.NewStyle().Foreground(cDim)
	if selected {
		_, border := overlayColors()
		edge = lipgloss.NewStyle().Foreground(lipgloss.Color(border)).Bold(true)
	}
	inner := cw - 2
	body := []string{"", lipgloss.NewStyle().Foreground(cAccent).Bold(true).Render("+ new session"), emberDim.Render("Enter or click names it"), "", ""}
	out := []string{edge.Render("╭" + strings.Repeat("─", inner) + "╮")}
	for _, r := range body {
		cell := " " + r
		out = append(out, edge.Render("│")+cell+strings.Repeat(" ", max(0, inner-ansi.StringWidth(cell)))+edge.Render("│"))
	}
	return append(out, edge.Render("╰"+strings.Repeat("─", inner)+"╯"))
}

// pickerBox is the switcher: a heading, the cards in rows, the keys.
func (m emberModel) pickerBox() string {
	w := max(18, m.width-2)
	cards, cols, cw := m.switcherCards(), cardCols(w), cardWidth(w)
	lines := []string{" " + lipgloss.NewStyle().Foreground(cAccent).Bold(true).Render("sessions") + emberDim.Render(fmt.Sprintf("  %d", len(cards)))}
	first, rows := m.cardRows()
	for i := first * cols; i < min(m.cardCount(), (first+rows)*cols); i += cols {
		var row []string
		for j := i; j < min(i+cols, m.cardCount()); j++ {
			if j == len(cards) {
				row = append(row, strings.Join(m.newSessionCard(j == m.chat.pickerSel, cw), "\n"))
				continue
			}
			row = append(row, strings.Join(m.sessionCardView(cards[j], j == m.chat.pickerSel, cw), "\n"))
		}
		lines = append(lines, lipgloss.JoinHorizontal(lipgloss.Top, intersperse(row, " ")...))
	}
	if m.chat.pickerRestore {
		lines = append(lines, m.closedLines(w)...)
	} else if m.chat.pickerDestroy != "" {
		lines = append(lines, emberClip(" "+emberCtxHot.Render("x again closes "+residentText(m.chat.pickerDestroy)+":")+
			emberDim.Render(" stops it and cancels its goal; its home is kept in removed-sessions, r restores it"), w))
	} else if m.chat.pickerNew {
		lines = append(lines, emberClip(" "+emberWarn.Render("new session:")+" "+residentText(m.chat.pickerName)+"█"+emberDim.Render("  Enter creates · Esc cancels"), w))
	} else {
		hint := " ←↑↓→ choose · Enter or click switches · n new · x x close · r restore · s start/stop · Esc back"
		if ansi.StringWidth(hint) > w { // a narrow terminal cut it before "Esc back": the short form keeps every key
			hint = " ↵ switch · n new · x x close · r restore · s start/stop · Esc back"
		}
		lines = append(lines, emberDim.Render(emberClip(hint, w)))
	}
	return strings.Join(lines, "\n")
}

func intersperse(xs []string, sep string) []string {
	var out []string
	for i, x := range xs {
		if i > 0 {
			out = append(out, sep)
		}
		out = append(out, x)
	}
	return out
}

// cardHeights is one height per card row the switcher draws, in order: a row is as tall as its tallest card, and a
// card with children is taller than the base seven lines by its children's rows (the workers row, then up to three
// child lines and a "+N more"), so a fixed seven undercounts it (#384 review).
func (m emberModel) cardHeights() []int {
	w := max(18, m.width-2)
	cols, cw := cardCols(w), cardWidth(w)
	cards := m.switcherCards()
	total := (m.cardCount() + cols - 1) / cols
	out := make([]int, 0, total)
	for i := 0; i < total; i++ {
		h := 1
		for j := i * cols; j < min((i+1)*cols, m.cardCount()); j++ {
			lines := len(m.newSessionCard(false, cw)) // the last card is "+ new session"
			if j < len(cards) {
				lines = len(m.sessionCardView(cards[j], false, cw))
			}
			h = max(h, lines)
		}
		out = append(out, h)
	}
	return out
}

// cardRows is the first card row shown and how many fit: the rows around the selection, as many as the height holds.
// The rows' own heights decide, not a fixed seven lines each: counting a tall card as seven drew the switcher past
// the bottom of the screen, and cardAt then mapped its lower lines to the row below it (#384 review).
func (m emberModel) cardRows() (first, rows int) {
	cols := cardCols(max(18, m.width-2))
	heights := m.cardHeights()
	total := len(heights)
	if total == 0 {
		return 0, 1
	}
	budget := m.height - 8
	if m.chat.pickerRestore { // the closed sessions' lines take the hint's place, five more at most
		budget -= 5
	}
	sel := m.chat.pickerSel / cols
	for k := total; k >= 1; k-- { // the most rows that fit, the selection's row at the window's bottom
		first = max(0, min(sel-k+1, total-k))
		sum := 0
		for i := first; i < first+k; i++ {
			sum += heights[i]
		}
		if sum <= budget || k == 1 {
			return first, k
		}
	}
	return 0, 1
}

// cardAt is the card under a click at (x, y) on the screen, or -1: the switcher sits directly above the status line.
func (m emberModel) cardAt(x, y int) int {
	top := m.height - lipgloss.Height(m.chatFoot(max(20, m.width))) - lipgloss.Height(m.pickerBox())
	row := y - top - 1
	if row < 0 || x < 0 {
		return -1
	}
	w := max(18, m.width-2)
	cols, cw := cardCols(w), cardWidth(w)
	first, rows := m.cardRows()
	heights := m.cardHeights()
	r := -1 // the row band the click falls in: each is as tall as its tallest card, so a short card is padded
	for i := first; i < min(first+rows, len(heights)); i++ {
		if row < heights[i] {
			r = i
			break
		}
		row -= heights[i]
	}
	if r < 0 {
		return -1
	}
	c := x / (cw + 1)
	if c >= cols {
		return -1
	}
	if i := r*cols + c; i < m.cardCount() {
		return i
	}
	return -1
}
