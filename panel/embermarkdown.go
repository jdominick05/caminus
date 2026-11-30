// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 jdominick05

package main

// embermarkdown.go: the chat's Markdown: when a text counts as Markdown, its bounded rendering, the open cards'
// drawings by renderer, and the wrap cache a growing live reply reuses.

import (
	"regexp"
	"slices"
	"strings"

	"charm.land/glamour/v2"
	"github.com/charmbracelet/x/ansi"
)

// chatMarkdown is the chat's Markdown drawing: its renderers, the open cards' source toggle and the cards' drawings.
type chatMarkdown struct {
	markdown     *glamour.TermRenderer
	cardMarkdown *glamour.TermRenderer // an open card's renderer: narrower by its rule's 5 cells
	mdSource     bool                  // Ctrl+Y: open cards show Markdown as its source, not rendered
	mdCache      map[mdKey]string      // each card text's drawing by cardMarkdown ("": as it is)
}

// wrapCache keeps the wrapped, styled lines of a growing text's finished part (everything up to its last newline),
// so a snapshot wraps only what arrived since the last one and the partial line at the end. A streamed reply only
// grows within a turn; anything else (a new width, a shorter text) starts over.
type wrapCache struct {
	width, done int
	lines       []string
}

func (c *wrapCache) wrap(s string, width int, style func(string) string) []string {
	cut := strings.LastIndexByte(s, '\n') + 1
	if c.width != width || cut < c.done {
		c.width, c.done, c.lines = width, 0, nil
	}
	if cut > c.done {
		for _, ln := range strings.Split(ansi.Wrap(strings.TrimSuffix(s[c.done:cut], "\n"), width, ""), "\n") {
			c.lines = append(c.lines, style(ln))
		}
		c.done = cut
	}
	out := slices.Clip(c.lines)
	for _, ln := range strings.Split(ansi.Wrap(s[cut:], width, ""), "\n") {
		out = append(out, style(ln))
	}
	return out
}

// forgetMarkdown drops every drawing and renderer made with the theme that was in force: syncChat builds them again
// from the theme now set. A cache keyed by width (headR) or by width and text (headMD) cannot know the theme changed,
// so each theme path drops them where the change happens rather than relying on syncChat running before the next
// frame is drawn.
func (m *emberModel) forgetMarkdown() {
	m.chat.markdown = nil
	clear(m.chat.mdCache)
	clear(m.chat.headMD)
	clear(m.chat.headR)
}

func (c *residentChat) renderMarkdown(text string) string {
	return renderWith(c.markdown, c.renderWidth-4, text)
}

// emberMarkdownRenderer is the renderer a reply and the expanded header draw prose with, wrapped at width. One
// constructor for both: the header kept its own copy of this call for the first frames before syncChat builds
// chat.markdown (#370 review P2).
func emberMarkdownRenderer(width int) *glamour.TermRenderer {
	r, _ := glamour.NewTermRenderer(glamour.WithStyles(emberMarkdownStyle()), glamour.WithWordWrap(width))
	return r
}

// wrapRaw wraps each of raw's lines to width, for text renderWith leaves as it is (not renderable, or a drawing past
// mdMaxOut). The goal's own lines are kept: a pasted traceback or an indented code line without a fence stays on its
// row, wrapped rather than cut by the terminal. Blank lines stay blank rows, which the expansion trims at its edges.
func wrapRaw(raw string, width int) string {
	if width < 1 {
		return raw
	}
	lines := strings.Split(raw, "\n")
	for i, ln := range lines {
		if ansi.StringWidth(ln) > width {
			lines[i] = ansi.Wrap(ln, width, " ")
		}
	}
	return strings.Join(lines, "\n")
}

// renderWith renders Markdown with r at most width cells wide (the replies' renderer, or an open card's). Text it
// cannot draw in bounded time (renderable), or whose drawing passes mdMaxOut, is shown as it is; what it draws goes
// through screenSafe (escapeHTML keeps entities from naming control bytes; the filter is the second line).
func renderWith(r *glamour.TermRenderer, width int, text string) string {
	text = residentText(text)
	if r == nil || !renderable(text) {
		return text
	}
	// fenced code goes to codePlate (a visible block: plate, language, highlighting); glamour left it as indented
	// text with no background, so a code block could not be told from prose. The prose around it is glamour's.
	var parts []string
	for _, seg := range splitFences(text) {
		if seg.code {
			parts = append(parts, codePlate(seg.lang, seg.text, max(10, min(width, readingWidth))))
			continue
		}
		if strings.TrimSpace(seg.text) == "" {
			continue
		}
		if rendered, err := r.Render(escapeHTML(seg.text)); err == nil {
			parts = append(parts, strings.Trim(rendered, "\n"))
		} else {
			parts = append(parts, seg.text)
		}
	}
	out := strings.Join(parts, "\n\n")
	if len(out) > mdMaxOut+32*len(text) {
		return text
	}
	return screenSafe(out)
}

// The bounds on what is rendered as Markdown. glamour's time grows far faster than the nesting of quotes and lists (a
// table and one line of 200 > took 3.8 s, 800 never finished), and the drawing runs on the UI's goroutine.
const (
	mdMaxDepth = 8         // quote and list levels at a line's start (and 4 columns of indent count one)
	mdMaxIn    = 512 << 10 // bytes of text
	mdMaxOut   = 64 << 10  // bytes of drawing, past 32 per byte of text
)

// renderable: text glamour draws in bounded time: at most mdMaxIn bytes, no line outside a fence nested deeper than
// mdMaxDepth.
func renderable(text string) bool {
	if len(text) > mdMaxIn {
		return false
	}
	for _, seg := range splitFences(text) {
		if seg.code {
			continue
		}
		for _, ln := range strings.Split(seg.text, "\n") {
			if nesting(ln) > mdMaxDepth {
				return false
			}
		}
	}
	return true
}

// nesting is how deep a line's start nests: each > and list marker one level, each 4 columns of indent one.
func nesting(ln string) int {
	depth, cols := 0, 0
	for ln != "" {
		switch {
		case ln[0] == ' ':
			cols++
			ln = ln[1:]
		case ln[0] == '\t':
			cols += 4
			ln = ln[1:]
		case ln[0] == '>':
			depth++
			ln = ln[1:]
		default:
			m := mdListRe.FindString(ln)
			if m == "" {
				return depth + cols/4
			}
			depth++
			ln = ln[len(m):]
		}
	}
	return depth + cols/4
}

// escapeHTML keeps text glamour would read as HTML as the text it is: < as an entity, so the HTML sanitiser never
// drops text that looks like a tag (a traceback's <stdin> and <module>), and &# as &amp;#, so a numeric reference
// (&#27; is ESC) shows as written instead of the byte it names; glamour shows both as written. Lines indented as code
// (4 columns) are left alone: an indented code block shows entities as they are written.
func escapeHTML(text string) string {
	if !strings.Contains(text, "<") && !strings.Contains(text, "&#") {
		return text
	}
	lns := strings.Split(text, "\n")
	for i, ln := range lns {
		if !strings.HasPrefix(ln, "    ") && !strings.HasPrefix(ln, "\t") {
			lns[i] = strings.NewReplacer("<", "&lt;", "&#", "&amp;#").Replace(ln)
		}
	}
	return strings.Join(lns, "\n")
}

var (
	mdHeadingRe = regexp.MustCompile(`^#{2,6} +\S`)
	mdTableSep  = regexp.MustCompile(`^\|?(\s*:?-+:?\s*\|)+(\s*:?-+:?\s*)?$`)
	mdListRe    = regexp.MustCompile(`^([-*+]|[0-9]{1,9}[.)])( |$)`)
	mdLineRe    = regexp.MustCompile("^# +\\S|`[^`]+`|\\*\\*[^*]+\\*\\*|\\[[^\\]]+\\]\\([^)]+\\)") // a level-1 heading, inline code, bold, a link
)

// looksLikeMarkdown is the one rule for when an open card's text is drawn as Markdown. Two parts:
//   - marks: it has two. A pipe table (a row starting with | over its |---| separator row) counts two; a closed ``` or
//     ~~~ fence, a heading of level 2 to 6 ("## " at a line's start) and two or more quote lines ("> ") one each. A
//     mark counts only at the very start of a line (after the > of a quote), so a diff's context lines, grep -n's
//     "12:## ..." and a script's "# comment" never count, and *, _ or a single heading alone leave output as it is;
//   - mostly Markdown: more than half of its non-blank lines are Markdown's own: in a fence or a table, a heading, a
//     quote or list line, or a line with inline code, bold or a link. A log that prints one table between its own
//     lines (a traceback, build lines, EXIT=0) stays as it is: rendered, it lost <stdin>, a*b*c and __init__'s marks.
func looksLikeMarkdown(text string) bool {
	lns, quotes := strings.Split(text, "\n"), 0
	quoted := make([]bool, len(lns))
	for i, ln := range lns {
		if strings.HasPrefix(ln, "> ") || ln == ">" {
			quotes++
		}
		quoted[i] = strings.HasPrefix(ln, ">")
		for strings.HasPrefix(ln, ">") { // a quote's content is Markdown too (a table or a fence inside it)
			ln = strings.TrimPrefix(ln[1:], " ")
		}
		lns[i] = strings.TrimRight(ln, " \r")
	}
	table, fenced, heading, fence, inTable := false, false, false, "", false
	lines, own := 0, 0 // non-blank lines, and those that are Markdown's own
	for i, ln := range lns {
		if ln == "" && !quoted[i] {
			inTable = false
			continue
		}
		lines++
		md := true
		switch f := fenceRe.FindStringSubmatch(ln); {
		case fence != "":
			if strings.HasPrefix(ln, fence) && strings.Trim(ln, fence[:1]) == "" {
				fence, fenced = "", true
			}
		case f != nil && f[1] == "":
			fence = f[2]
		case mdHeadingRe.MatchString(ln):
			heading = true
		case strings.HasPrefix(ln, "|") && i+1 < len(lns) && mdTableSep.MatchString(lns[i+1]):
			table, inTable = true, true
		case inTable && (strings.HasPrefix(ln, "|") || mdTableSep.MatchString(ln)):
		default:
			inTable = false
			md = quoted[i] || mdListRe.MatchString(ln) || mdLineRe.MatchString(ln)
		}
		if md {
			own++
		}
	}
	marks := 0
	for _, mark := range []bool{table, table, fenced, heading, quotes >= 2} {
		if mark {
			marks++
		}
	}
	return marks >= 2 && 2*own > lines
}

// openCardMarkdown is an open card's text (cardSource) rendered as Markdown to sit behind the card's rule, "" when it
// is drawn as it is: the source view (Ctrl+Y), a program's output that is not clearly Markdown (looksLikeMarkdown),
// more than an open card shows (its last 5000 lines), or text renderWith leaves as it is. Each text is rendered once
// per renderer (mdCache).
func (c *residentChat) openCardMarkdown(e residentEvent) string {
	text, prose := cardSource(e)
	if c.mdSource || c.cardMarkdown == nil || text == "" {
		return ""
	}
	key := mdKey{text, prose}
	if out, ok := c.mdCache[key]; ok {
		return out
	}
	out := ""
	if strings.Count(text, "\n") < 5000 && (prose || looksLikeMarkdown(text)) && renderable(residentText(text)) {
		if out = renderWith(c.cardMarkdown, c.renderWidth-8, text); out == residentText(text) {
			out = "" // (its drawing passed mdMaxOut)
		}
	}
	if c.mdCache != nil {
		c.mdCache[key] = out
	}
	return out
}

// mdKey is a card text in the drawing cache, with whether it is a model's words (cardSource).
type mdKey struct {
	text  string
	prose bool
}

// toggleMarkdownSource flips how open cards show Markdown text (looksLikeMarkdown): rendered, or its source as it came.
func (m emberModel) toggleMarkdownSource() emberModel {
	m.chat.mdSource = !m.chat.mdSource
	m.msg = map[bool]string{true: "Markdown in open cards: the source · Ctrl+Y renders it",
		false: "Markdown in open cards: rendered · Ctrl+Y shows the source"}[m.chat.mdSource]
	return m.redrawInPlace()
}
