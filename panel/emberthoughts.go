// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

// emberthoughts.go: the thought box's stream: the last replies' thought chains, then the reply being written.

import (
	"encoding/json"
	"strings"

	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
)

// thoughtRows is the number of lines of thoughts the box under the transcript (liveBlock) shows, generating or not.
const thoughtRows = 8

// thoughts is the stream liveBlock shows: the last few replies' thought chains, oldest first, then the reply being
// written. A chain is the reply's reasoning when the model shows it, else its own words and the tools it called (a
// model that answers without reasoning, as DeepSeek on DeepInfra does, left the box saying "no thinking"). It keeps
// the current goal's chains; with none yet it keeps the latest from any goal, so the box never empties.
func (m emberModel) thoughts(width int) []string {
	gid := ""
	if g := m.activeGoal(); g != nil {
		gid = g.ID
	}
	chains := m.thoughtChains(gid)
	if len(chains) == 0 && gid != "" {
		chains = m.thoughtChains("")
	}
	var out []string
	wrap := func(text string, st lipgloss.Style) {
		text = strings.ReplaceAll(text, "\t", "    ") // a tab is one cell to the wrapper and up to eight on screen
		for _, ln := range strings.Split(ansi.Wordwrap(residentText(strings.TrimSpace(text)), max(8, width), " "), "\n") {
			out = append(out, st.Render(ln))
		}
	}
	for _, c := range chains {
		if len(out) > 0 {
			out = append(out, "")
		}
		if c.text != "" {
			wrap(c.text, emberThink)
		}
		for _, t := range c.tools {
			out = append(out, ansi.Truncate(emberDim.Render("→ ")+emberTool.Render(t), max(8, width), "…"))
		}
	}
	if m.chat.live.active {
		if len(out) > 0 {
			out = append(out, "")
		}
		out = append(out, m.chat.live.body(width)...)
	}
	return out
}

type thoughtChain struct {
	text  string
	tools []string
}

// thoughtChains is the last six replies of a goal ("" = any) that carry a thought: their reasoning, else their words,
// with the tools each called. A long one keeps its tail.
func (m emberModel) thoughtChains(gid string) []thoughtChain {
	var chains []thoughtChain
	for i := len(m.residentEvents) - 1; i >= 0 && len(chains) < 6; i-- {
		e := m.residentEvents[i]
		if e.Kind != "assistant" || (gid != "" && e.Goal != gid) {
			continue
		}
		text, _ := e.Data["reasoning"].(string)
		if strings.TrimSpace(text) == "" {
			text, _ = e.Data["content"].(string)
		}
		if len(text) > 3000 {
			text = "…" + text[len(text)-3000:]
		}
		var tools []string
		calls, _ := e.Data["tool_calls"].([]any)
		for _, raw := range calls {
			call, _ := raw.(map[string]any)
			f, _ := call["function"].(map[string]any)
			name, _ := f["name"].(string)
			var args map[string]any
			if s, _ := f["arguments"].(string); s != "" {
				_ = json.Unmarshal([]byte(s), &args)
			}
			what := name
			for _, k := range []string{"command", "pattern", "glob", "path", "query", "url", "check", "evidence", "summary", "question"} {
				if v, _ := args[k].(string); strings.TrimSpace(v) != "" {
					what += "  " + oneLine(residentText(v))
					break
				}
			}
			tools = append(tools, what)
		}
		if strings.TrimSpace(text) == "" && len(tools) == 0 {
			continue
		}
		chains = append([]thoughtChain{{strings.TrimSpace(text), tools}}, chains...)
	}
	return chains
}
