// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

// emberhead.go: the chat's header: the title line, the goal under it, and that goal expanded in full (Alt+G).

import (
	"fmt"
	"strings"

	tea "charm.land/bubbletea/v2"
	"charm.land/glamour/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
)

// headState is the goal under the chat's title expanded in full (Alt+G): where it is open, its scroll and its drawings.
type headState struct {
	headOpen bool                          // Alt+G: the whole goal under the title, as Markdown
	headFor  string                        // the goal it was opened on: a switch to another goal hides it
	headTop  int                           // the expanded goal's first row (PgUp/PgDn scroll it)
	headMD   map[headKey]string            // the expanded goal's drawing, by width and source
	headR    map[int]*glamour.TermRenderer // the expansion's renderer by wrap width, until syncChat builds markdown
}

// chatHead is the header with the whole goal: beside the agent and its state when it fits, else on its own lines
// under them (three at most). The goal was cut at 47 characters before.
// goalAim is what a goal works toward now: its prompt, or, once a nudge from its human was followed by a new done
// check (the goal re-aimed: a user started a block-breaker game and then asked for a design review in the same goal),
// that message. redirected says which. A steer never re-aims the goal: it redirects the plan inside the goal it was
// sent to, so the goal stays in the header and the steer keeps its one marked line in the transcript.
func (m emberModel) goalAim(g *residentGoal) (text string, redirected bool) {
	text, msg, checked := g.Prompt, "", false
	for _, e := range m.residentEvents {
		if e.Goal != g.ID {
			continue
		}
		switch e.Kind {
		case "user_message":
			if k, _ := e.Data["kind"].(string); k == "steer" {
				continue // (the header showed the steer's words in place of the goal)
			}
			if t, _ := e.Data["text"].(string); strings.TrimSpace(t) != "" && checked {
				msg = t // (a message before the first done check refines the prompt; it does not redirect it)
			}
		case "done_check":
			if msg != "" {
				text, redirected, msg = msg, true, ""
			}
			checked = true
		}
	}
	return text, redirected
}

// headGoalRowsUnderTitle is the goal's wrapped lines the collapsed header draws under its title: cut to headLines.
// chatHead draws these rows and selectedText copies the goal over exactly the rows they occupy.
func headGoalRowsUnderTitle(goalText string, w int) []string {
	shown := headWrappedLines(goalText, w)
	if len(shown) > headLines {
		shown = shown[:headLines]
	}
	return shown
}

// headExpansion is what the expanded header shows of the goal: the rows drawn under the title, the goal row the
// first of them is, and how many rows the goal has. One computation, read by the drawing, the copy (emberselect)
// and scrollHead alike: computed twice, a stale headTop against a shorter body could put the scroll footer under
// rows the copy does not call the goal.
type headExpansion struct {
	rows  []string // the goal rows under the title (headTop applied, capped at headRows)
	top   int      // the goal row rows[0] is
	lines int      // how many rows the whole goal has
}

// maxTop is the last row the expansion can start at: the last screenful of the goal. len(rows) is the screenful
// itself — headRows when the goal is longer, every row when it is not — so this is 0 for a goal that fits.
func (e headExpansion) maxTop() int { return max(0, e.lines-len(e.rows)) }

// trimBlankEdges is rows without the blank rows at either end: glamour draws one above its text and one below it,
// and they are not rows of the goal (the expansion's count and the copy both read the goal's own rows).
func trimBlankEdges(rows []string) []string {
	for len(rows) > 0 && strings.TrimSpace(rows[0]) == "" {
		rows = rows[1:]
	}
	for len(rows) > 0 && strings.TrimSpace(rows[len(rows)-1]) == "" {
		rows = rows[:len(rows)-1]
	}
	return rows
}

// headExpansion computes the expansion at width w. A body with no rows falls back to the collapsed rows, so the
// footer is never drawn over rows that are not the goal.
func (m emberModel) headExpansion(w int) headExpansion {
	body := m.headExpandedBody(w)
	if body == "" {
		return headExpansion{rows: headGoalRowsUnderTitle(m.headGoalText(), w), lines: 1}
	}
	lines := trimBlankEdges(strings.Split(body, "\n"))
	// glamour draws a blank row above its text and one below it; they are not goal rows, and counting them promised
	// a line the expansion does not show (#370 review P2). Trimmed here, so the drawing, the footer's "of M" and
	// the copy all count the goal's own rows.
	if len(lines) == 0 {
		return headExpansion{rows: headGoalRowsUnderTitle(m.headGoalText(), w), lines: 1}
	}
	rows := m.headRows()
	top := min(max(0, m.chat.headTop), max(0, len(lines)-rows))
	shown := lines[top:]
	if len(shown) > rows {
		shown = shown[:rows]
	}
	return headExpansion{rows: shown, top: top, lines: len(lines)}
}

func (m emberModel) chatHead(w int) string {
	state, steps, goalText := m.headParts()
	agent := residentText(m.agentName)
	if m.headShown() {
		return m.headExpanded(agent, state, steps, w)
	}
	// The header with the goal on its title line, built once: its own report of the cut fixes the layout test and
	// the uncut header is exactly this string, which chatHead used to build a second time on every frame (and
	// bodyHeight on every poll).
	withGoal, cutOnTitle := shellHeader(agent, state, goalText, steps, w)
	if !headCutParts(goalText, cutOnTitle, w) { // (the layout test: the expansion test is headExpandableParts)
		return withGoal
	}
	head, _ := shellHeader(agent, state, "", steps, w)
	title, rule, _ := strings.Cut(head, "\n")
	goalSt := lipgloss.NewStyle().Foreground(cBlue)
	shown := headGoalRowsUnderTitle(goalText, w)
	for i, ln := range shown {
		shown[i] = "  " + goalSt.Render(ln)
	}
	out := title + "\n" + strings.Join(shown, "\n")
	// A cut goal says so, with the key that shows the rest (it was a bare "…" on the third line: the header looked
	// like the whole goal, cut short by the terminal). The count is the drawn rows the header hides — the expansion's
	// own unit, so the hint, its key and the footer's "lines 1–N of M" agree. Counting the flattened wrap instead
	// said "no more lines" for a list whose rows are short and many (#370 review P1).
	if m.headExpandableParts(goalText, m.headGoalText(), cutOnTitle, w) {
		if cut := m.headExpansion(w).lines - len(shown); cut > 0 {
			out += "\n" + emberDim.Render("  … ("+plural(cut, "more line", "more lines")+", Alt+G expands)")
		}
	}
	return out + "\n" + rule
}

// headParts is the header's state, its step count and the goal's text on one line.
func (m emberModel) headParts() (state string, steps int, goal string) {
	state = "stopped"
	if m.resident.DaemonAlive {
		state = "listening"
	}
	// a new goal being written (Ctrl+N, /new, after /cancel) is no goal yet: the header showed the previous one's
	// "completed" over a new-goal composer
	if sel := m.selectedResidentGoal(); sel != nil && !(m.chat.newGoal && m.chat.forceNew) {
		state, steps = sel.State, sel.Steps
		if at := m.parkedUntil(sel.ID); at != "" {
			state = "parked until " + at // (the status still says working)
		}
		// (#358) the shown goal is not the running one: say so, or its "paused" reads as what the agent is doing
		// while the transcript below streams another goal's work.
		if run := m.activeGoal(); run != nil && run.ID != sel.ID && !goalRunning(sel.State) {
			state = "viewing " + sel.State + " · " + shortGoal(run.ID) + " working"
		}
	}
	if sel := m.selectedResidentGoal(); sel != nil && sel.State == "working" && m.waitingForYou(sel.ID) {
		state = "waiting for you"
	}
	goal = strings.Join(strings.Fields(m.headGoalText()), " ")
	if m.statusAt.IsZero() {
		// no status yet (a session just opened or switched to): its blank state is not "stopped", which flashed
		// with the empty-session welcome on every switch
		state, steps, goal = "loading…", 0, ""
	} else if !m.resident.DaemonAlive {
		// a stopped daemon runs nothing, whatever its goals last recorded: the header said "working" for an hour
		// after a stop while a newly queued goal waited
		state = "stopped · /start"
	}
	return state, steps, goal
}

// headGoalText is the selected goal as its human wrote it, its lines kept (the expanded header draws it as Markdown,
// so a list or a code block keeps its shape), "↪ " before a goal re-aimed by a message, and "" when the chat shows
// no goal (a new goal being written, or no status yet).
func (m emberModel) headGoalText() string {
	sel := m.selectedResidentGoal()
	if m.statusAt.IsZero() || sel == nil || (m.chat.newGoal && m.chat.forceNew) {
		return ""
	}
	aim, redirected := m.goalAim(sel)
	aim = residentText(aim)
	if redirected {
		aim = "↪ " + aim
	}
	return aim
}

// headLines is how many lines of the goal the collapsed header keeps.
const headLines = 3

// headWrappedLines is the goal's one-line text wrapped to the header's width.
func headWrappedLines(goal string, w int) []string {
	return strings.Split(ansi.Wrap(goal, max(10, w-4), " "), "\n")
}

// headCutParts is the layout test over a header the caller has already built (chatHead draws that same string), so
// it costs no second build on a frame: does the goal go under the title at all. cutOnTitle is the header's own
// report that it cut the goal off the title row beside the agent; the two clauses answer different questions, and
// neither alone is the expansion test: cutOnTitle is "the goal is not whole on the title line", headWrapsPastLines
// is "the goal has more rows than the collapsed header draws" — only the second means some of the goal is hidden
// (headExpandableParts is that question).
func headCutParts(goalText string, cutOnTitle bool, w int) bool {
	return (goalText != "" && cutOnTitle) || headWrapsPastLines(goalText, w)
}

// headUnderTitle is headCutParts over the header the model builds: chatHead drew the goal under the title, so the
// rows selectedText substitutes over are there (a goal whole on the title row has none).
func (m emberModel) headUnderTitle(w int) bool {
	state, steps, goalText := m.headParts()
	_, cutOnTitle := shellHeader(residentText(m.agentName), state, goalText, steps, w)
	return headCutParts(goalText, cutOnTitle, w)
}

// headWrapsPastLines: the FLATTENED goal wraps to more rows than the collapsed header draws (headLines). It is the
// layout test only — does the goal go under the title at all — and not the expansion test: it measures the one-line
// text the title row holds, while the expansion draws the goal's own lines as Markdown, and the two disagree for
// every goal with short lines and many of them (a list, a fenced block, a hand-written brief). Twelve list items at
// 100 columns flatten to three wrapped rows and render to thirteen: this returns false while the expansion has ten
// rows to show, which is the #316 unreachable-goal case in a new disguise (#370 review P1).
func headWrapsPastLines(goalText string, w int) bool {
	return goalText != "" && len(headWrappedLines(goalText, w)) > headLines
}

// headExpandableParts: the expanded form draws more rows than the collapsed header shows of the goal, so opening it
// reveals rows the header does not. This is the expansion test — the hint, Alt+G and a click on the header all read
// it through headExpandable, so the key, the hint and the drawing answer one question (#370 review P1). The rows are
// compared against the block chatHead draws under the title (headGoalRowsUnderTitle), the same rows the copy
// substitutes; a goal whole on the title row (cutOnTitle false) is never offered an expansion that would repeat it.
// The drawn rows come from headExpandedBody, the renderer headExpanded draws with, so "more lines" in the hint and
// "lines 1–N of M" in the expansion's footer count the same text, in the same unit.
func (m emberModel) headExpandableParts(goalText, raw string, cutOnTitle bool, w int) bool {
	if raw == "" {
		return false
	}
	// Nothing is hidden when the goal is one flattened row the header draws whole. A goal the title row holds in
	// full (no cut) whose words all fit was offered "1 more line" for a reflow, and opening it showed the same
	// words over two rows (#370 review P2). Its own line breaks are rows the title row cannot show, so those are
	// hidden whatever the flattened wrap says — headParts flattens the goal for the title, which is why the raw
	// text is asked too.
	if !cutOnTitle && !strings.Contains(raw, "\n") {
		return false
	}
	if !headWrapsPastLines(goalText, w) && !strings.Contains(raw, "\n") {
		return false
	}
	return m.headExpansion(w).lines > len(headGoalRowsUnderTitle(goalText, w))
}

// headExpandable is headExpandableParts over the header the model builds; toggleHead (a key press, once) uses it, and
// chatHead passes the header it has already built so no frame pays for a second one.
func (m emberModel) headExpandable(w int) bool {
	state, steps, goalText := m.headParts()
	_, cutOnTitle := shellHeader(residentText(m.agentName), state, goalText, steps, w)
	return m.headExpandableParts(goalText, m.headGoalText(), cutOnTitle, w)
}

// headShown: the whole goal is under the title now. Alt+G opened it on one goal, and it stays open only while the chat
// still shows that goal: Ctrl+N or a switch to another goal hides the text, so the expansion is hidden with it rather
// than eating the next Esc for a goal that is not on the screen. The goal's id, not its text: a message that re-aims
// it (the "↪ " prefix) is the same goal still on the screen.
func (m emberModel) headShown() bool {
	if !m.chat.headOpen || m.headGoalText() == "" {
		return false
	}
	sel := m.selectedResidentGoal()
	return sel != nil && sel.ID == m.chat.headFor
}

// headRows is how many rows of the expanded goal the header shows at once: half the screen less the title and the
// rule, so the transcript keeps some room under it.
// The 12-row floor is what keeps this at three rows on a tiny terminal (below 24 rows, h/2-3 is under 9 and would
// reach 0 at 6): with it, h/2-3 is never below 3, so the outer max(3, …) that used to wrap it could not be reached.
func (m emberModel) headRows() int { return max(12, m.height)/2 - 3 }

// headExpanded is the header with the whole goal under the title, drawn as Markdown like a reply, capped at half
// the screen and scrolled by headTop (PgUp/PgDn; Alt+G or Esc collapses it).
func (m emberModel) headExpanded(agent, state string, steps, w int) string {
	head, _ := shellHeader(agent, state, "", steps, w)
	title, rule, _ := strings.Cut(head, "\n")
	// The rows, the row they start at and the goal's length all come from one computation, the same one the copy
	// reads.
	e := m.headExpansion(w)
	out := title
	for _, ln := range e.rows {
		out += "\n  " + ln
	}
	if len(e.rows) > 0 && (e.top > 0 || e.lines > e.top+len(e.rows)) {
		// cut to the width as renderChat's clip does: the hint is ~66 columns, and at 40 or 60 the terminal wrapped it,
		// leaving the frame one row taller than the screen (the title scrolled off the top)
		out += "\n" + emberDim.Render(ansi.Truncate(fmt.Sprintf("  … lines %d–%d of %d · PgUp/PgDn scrolls · Alt+G or Esc collapses",
			e.top+1, e.top+len(e.rows), e.lines), max(10, w-4), ""))
	}
	return out + "\n" + rule
}

// scrollHead moves the expanded goal's first row by n, and reports whether it moved: a goal that fits its half of
// the screen has nowhere to go, and PgUp/PgDn must then page the transcript as they always did.
func (m *emberModel) scrollHead(n int) bool {
	// The rows, the row the display is on and the last row all come from the same computation the drawing uses.
	e := m.headExpansion(max(20, m.width))
	// The row the display is on, not the one the state holds: the goal under the title can change while the
	// expansion stays open (a re-aim keeps headFor, so headShown stays true), and headExpansion clamps the stale
	// row for drawing. Clamped here too, a press moves from what is on the screen instead of being eaten by rows
	// the display never showed. The clamp is written back, so the state does not keep the stale row either.
	was := e.top
	top := max(0, min(was+n, e.maxTop()))
	m.chat.headTop = top
	return top != was
}

// headKey is a goal's text in the expanded header's drawing cache, with the width it was drawn at.
type headKey struct {
	width int
	text  string
}

// headMDMax bounds headMD. It is keyed by width and goal text, and syncChat clears it only when the width changes,
// so a long run that shows many goals (each re-aim is a new text) would keep every drawing for the life of the
// process. Past the bound one other drawing is evicted per insert: only the goal on the screen is ever asked for,
// and dropping that one too would re-render it on the very next frame.
const headMDMax = 8

// headExpandedBody is the goal drawn as Markdown, as the expanded header shows it. chatHead runs on every frame (and
// bodyHeight on every poll), and glamour rendering a 2,000-character goal each time is not free, so the drawing is
// kept in headMD: a map, whose writes (and clears) a value receiver keeps (mdCache is the same).
func (m emberModel) headExpandedBody(w int) string {
	text := m.headGoalText()
	key := headKey{width: w, text: text}
	if d, ok := m.chat.headMD[key]; ok {
		return d
	}
	wrap := max(10, min(w-4, readingWidth))
	r := m.chat.markdown
	if r == nil {
		// Before syncChat has built chat.markdown (the first frames of a session, or a theme switch that clears
		// it), the expansion used to build a renderer per call: chatHead runs on every frame and bodyHeight on
		// every poll, so one wide goal cost a glamour renderer per frame. Kept by wrap width, whose
		// set is as small as the terminal's; the map is made in initChat and renewed on a resize.
		r = m.chat.headR[wrap]
		if r == nil {
			r = emberMarkdownRenderer(wrap)
			m.chat.headR[wrap] = r
		}
	}
	// renderWith leaves text it cannot draw in bounded time as it is (not renderable, or a drawing past mdMaxOut),
	// and a goal with one pasted line nested past mdMaxDepth drew rows wider than the terminal (2,003 columns at
	// 100): the terminal clips them or wraps them, and either way the goal is unreadable again (#316). Wrapping the
	// drawing leaves glamour's own rows alone (they are already within wrap) and fits the fallback, in the unit the
	// footer and headExpansion count, so every open row fits (#370 review P1).
	body := wrapRaw(renderWith(r, max(10, w-4), text), wrap)
	if m.chat.headMD != nil {
		if len(m.chat.headMD) >= headMDMax {
			// One other drawing goes, not the whole cache: the goal on the screen is asked for every frame, and a
			// clear dropped its drawing with the rest, so the next frame rendered it again. Any one
			// key will do — map order is the eviction order this cache never promised.
			for k := range m.chat.headMD {
				if k != key {
					delete(m.chat.headMD, k)
					break
				}
			}
		}
		m.chat.headMD[key] = body
	}
	return body
}

// collapseHead closes the goal under the title and forgets the row it was scrolled to. Every way out (Alt+G, Esc)
// goes through here, so a new expansion always opens at its first line.
func (m *emberModel) collapseHead() { m.chat.headOpen, m.chat.headFor, m.chat.headTop = false, "", 0 }

// toggleHead expands the goal under the title, or collapses it back to its three lines. Only a goal with rows the
// collapsed header does not draw opens (headExpandable, the same question the hint asks: a gate on the flattened
// wrap refused a short-line list whose expansion draws twelve rows — #370 review P1) — headParts is walked here,
// once per key press, rather than on every frame.
func (m emberModel) toggleHead() (tea.Model, tea.Cmd) {
	if m.headShown() {
		m.collapseHead()
		return m, nil
	}
	if !m.headExpandable(max(20, m.width)) {
		return m, nil
	}
	m.chat.headOpen, m.chat.headFor, m.chat.headTop = true, m.headGoalID(), 0
	return m, nil
}

// headGoalID is the selected goal's id, or "" when the chat shows no goal: the same cases headGoalText blanks for
// *status* (no status yet, no selected goal, a new goal being written), not the text it ends up with. Keying it off
// the text read a goal whose prompt is blank as "no goal", so an expansion opened on it stored "" and could never
// match that goal again.
func (m emberModel) headGoalID() string {
	if m.statusAt.IsZero() || (m.chat.newGoal && m.chat.forceNew) {
		return ""
	}
	if sel := m.selectedResidentGoal(); sel != nil {
		return sel.ID
	}
	return ""
}
