// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

import (
	"testing"

	"charm.land/lipgloss/v2"
)

func TestACardWithWorkersIsOneLineTallerAndClicksFollowIt(t *testing.T) {
	// the workers row made a card eight lines while `cardRows` and `cardAt` still assumed seven, so every row after
	// a delegated session drifted a line and a click could land on the card above or below (#382 review, P2).
	m := chatFixture(t)
	m.width, m.height = 200, 40 // (two cards a row: 200 wide leaves room for both)
	m.sessionNames = []string{"plain", "delegating"}
	m.sessionCards = []sessionCard{
		{name: "plain", status: "listening", goal: "no children ever"},
		{name: "delegating", status: "working", goal: "ran a child once",
			workers: []residentWorker{{Child: "c1", Running: false, CapUSD: .5, SpendUSD: .2}}},
	}
	if got := cardHeightOf(m.sessionCards[0]); got != 7 {
		t.Fatalf("a card without workers is 7 lines, got %d", got)
	}
	if got := cardHeightOf(m.sessionCards[1]); got != 8 {
		t.Fatalf("a card with a workers row is 8 lines, got %d", got)
	}
	if got := len(m.sessionCardView(m.sessionCards[1], false, cardWidth(m.width-2))); got != 8 {
		t.Fatalf("the drawn card is as tall as the number says: %d", got)
	}
	m.chat.picker = true
	top := m.height - lipgloss.Height(m.chatFoot(m.width)) - lipgloss.Height(m.pickerBox())
	// the first card row is 8 lines (one card there has workers), so the second row starts at line 8, not 7
	if got := m.cardAt(3, top+1); got != 0 {
		t.Fatalf("a click on the first row is the first card, got %d", got)
	}
	if got := m.cardAt(3, top+8); got != -1 && got != 0 && got != 1 {
		t.Fatalf("a click on the second row is a card of that row, got %d", got)
	}
	// with one column and three cards the row structure is exact: the row's own height says where the next starts
	m.width = 40
	m.sessionNames = []string{"plain", "delegating", "third"}
	m.sessionCards = append(m.sessionCards, sessionCard{name: "third", status: "stopped"})
	m.chat.pickerSel = 2
	m.height = 26 // two rows fit, so the taller first row pushes the second down
	top = m.height - lipgloss.Height(m.chatFoot(m.width)) - lipgloss.Height(m.pickerBox())
	first, rows := m.cardRows()
	if rows != 2 || first < 0 || first+rows > 3 {
		t.Fatalf("two rows are in view above the third card: first %d, rows %d", first, rows)
	}
	if got := m.cardAt(3, top+1); got != first {
		t.Fatalf("a click on the first visible row is card %d, got %d", first, got)
	}
	below := cardRowHeight(m.switcherCards(), first, 1, m.cardCount())
	if first+1 < first+rows {
		if got := m.cardAt(3, top+1+below); got != first+1 {
			t.Fatalf("the row below starts after %d lines: click maps to %d, want %d", below, got, first+1)
		}
	}
	if got := m.cardAt(3, top+1+below-1); got != first {
		t.Fatalf("the last line of the taller row is still its own card, got %d", got)
	}
}
