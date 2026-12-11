// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

// embersessioncards_test.go: the session switcher's geometry - a card with children is taller than the base
// seven lines, so the box and the click mapping measure each row as it is drawn.

import (
	"testing"

	"charm.land/lipgloss/v2"
)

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
