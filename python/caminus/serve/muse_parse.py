"""Streaming Channel / ATEM output parser for Muse-Glimmer models.

Splits Muse-Glimmer assistant turns into reasoning, content and ATEM XML tool calls incrementally:

    to=self<|message|>...<|eom|>
    <|start|>assistant to=commentary<|message|>...<|eom|>
    <|start|>assistant to=<tool_name><|message|><atem:function_calls>
    <atem:invoke name="$FUNCTION_NAME">
    <atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls><|eom|>
    <|start|>assistant to=user<|message|>...<|eot|>

Implements the exact caminus.serve.toolparse.OutputParser streaming API:
  * feed(text) -> list of events
  * finish() -> list of remaining events
  * result() / .msg / .message -> ParsedMessage
  * .events -> cumulative list of all emitted events
  * .notes -> leniency notes (compatible with agentmon.tool_call_report)
  * .finished, .held

Event tuples (identical to OutputParser):
  ('reasoning', text)        private reasoning from to=self
  ('content', text)          user-visible text from to=commentary and to=user
  ('tool_start', i, name)    tool call i opened, name HTML-unescaped and resolved via ToolSet.resolve
  ('tool_args', i, piece)    append-only piece of call i's JSON arguments string
  ('tool_end', i)            tool call i closed (complete=True or closed at EOF with complete=False)

Wire-format rules pinned by Muse-Glimmer's chat_template.jinja:
  * String and scalar parameters are written as-is; lists and objects use JSON.
  * Spaces and newlines inside string parameter values are NEVER stripped.
  * HTML entities (&amp;, &quot;, &#39;, &lt;, &gt;) are unescaped ONLY in XML attribute values
    (name="..."), NEVER inside parameter bodies.
  * Control tokens (<|start|>, <|message|>, <|eom|>, <|eot|>, <|end_of_text|>), channel headers
    (to=<recipient>), and <atem:...> tags (or partial prefixes thereof) NEVER leak into reasoning
    or content deltas under any streaming chunking.
"""
import html
import json
import re

from .toolparse import (
    ALL_TYPES,
    MAX_NAME,
    T_STR,
    WS,
    ParsedMessage,
    ToolCall,
    ToolSet,
    _KIND_OK,
    _hold_point,
    _is_prefix_of_any,
    _jesc,
    _pythonish_to_json,
    _ws,
    json_kind,
)

START_TAG = '<|start|>'
MSG_TAG = '<|message|>'
EOM_TAG = '<|eom|>'
EOT_TAG = '<|eot|>'
END_TEXT_TAG = '<|end_of_text|>'
ATEM_OPEN = '<atem:function_calls>'
ATEM_CLOSE = '</atem:function_calls>'
INVOKE_OPEN = '<atem:invoke'
INVOKE_CLOSE = '</atem:invoke>'
PARAM_OPEN = '<atem:parameter'
PARAM_CLOSE = '</atem:parameter>'

_CTRL_TAGS = (EOM_TAG, EOT_TAG, END_TEXT_TAG, START_TAG)
_ALL_HEADER_TAGS = (START_TAG, MSG_TAG, EOM_TAG, EOT_TAG, END_TEXT_TAG)
_ATEM_VALUE_FOLLOW = (
    PARAM_OPEN,
    INVOKE_CLOSE,
    ATEM_CLOSE,
    INVOKE_OPEN,
    EOM_TAG,
    EOT_TAG,
    END_TEXT_TAG,
    START_TAG,
)
_TOOL_OPEN_PREFIXES = (
    ATEM_OPEN,
    INVOKE_OPEN + ' ',
    INVOKE_OPEN + '\t',
    INVOKE_OPEN + '\n',
    INVOKE_OPEN + '\r',
    INVOKE_OPEN + '>',
    EOM_TAG,
    EOT_TAG,
    END_TEXT_TAG,
    START_TAG,
)
_INVOKE_SEEK_PREFIXES = (INVOKE_OPEN, ATEM_CLOSE) + _CTRL_TAGS
_PARAM_SEEK_PREFIXES = (PARAM_OPEN, INVOKE_CLOSE, ATEM_CLOSE, INVOKE_OPEN) + _CTRL_TAGS
_TOOL_AFTER_PREFIXES = _CTRL_TAGS + (ATEM_OPEN, INVOKE_OPEN)

_ATTR_NAME_RE = re.compile(r'''\bname\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>"']+))''')
_HEADER_AFTER_START_RE = re.compile(r'^(?:assistant(?:\s+|$))?(?:to=(.*))?$', re.DOTALL)

# Parser states
(
    S_HEADER,
    S_REASONING,
    S_CONTENT,
    S_TOOL_OPEN,
    S_INVOKE_SEEK,
    S_INVOKE_ATTR,
    S_PARAM_SEEK,
    S_PARAM_ATTR,
    S_PARAM_VALUE,
    S_TOOL_AFTER,
    S_DONE,
) = range(11)


def coerce_atem_value(raw, types):
    """(JSON text, lenient) for an ATEM parameter value given its JSON-schema types.

    Matches Muse-Glimmer's chat_template.jinja rules:
      - string-only schema: preserve exact whitespace/newlines as a JSON string.
      - mixed schema (includes string): accept unstripped valid JSON of an allowed non-string type
        (so e.g. '42', 'true', '[1, 2]', '{"a": 1}', 'null' coerce cleanly while ' 42 ' stays string).
      - non-string schema: accept valid JSON directly, else strip/convert Python literals (lenient),
        else fall back to a JSON string so tool arguments are always valid JSON.
    """
    if types == frozenset((T_STR,)):
        return '"' + _jesc(raw) + '"', False
    if T_STR in types:
        allowed = {_KIND_OK[t] for t in types if t in _KIND_OK}
        if json_kind(raw) in allowed:
            return raw, False
        return '"' + _jesc(raw) + '"', False
    if json_kind(raw) is not None:
        return raw, False
    stripped = raw.strip(WS)
    for cand in (stripped, _pythonish_to_json(stripped)):
        if json_kind(cand) is not None:
            return cand, True
    return '"' + _jesc(raw) + '"', True


def _extract_name_attr(attr_text):
    """Extract and HTML-unescape the name="..." attribute from an <atem:invoke ...> or <atem:parameter ...> tag."""
    m = _ATTR_NAME_RE.search(attr_text)
    if not m:
        return None
    raw = m.group(1) if m.group(1) is not None else (m.group(2) if m.group(2) is not None else m.group(3))
    return html.unescape(raw)


def _find_tag_close(buf, max_len):
    """Find closing '>' of an ATEM opening tag outside quotes.

    Returns (status, pos):
      ('ok', gt_idx)     found closing '>' at gt_idx
      ('abort', cut_idx) malformed (nested '<atem:' / '</atem:' / control token or too long) at cut_idx
      ('wait', 0)        incomplete, need more text
    """
    in_q = None
    i = 0
    n = len(buf)
    while i < n:
        if i > max_len:
            return 'abort', i
        c = buf[i]
        if in_q is not None:
            if c == in_q:
                in_q = None
            elif c == '<' and (buf.startswith('<|', i) or buf.startswith('<atem:', i) or buf.startswith('</atem:', i)):
                return 'abort', i
            i += 1
            continue
        if c in ('"', "'"):
            in_q = c
            i += 1
            continue
        if c == '>':
            return 'ok', i
        if c == '<':
            if buf.startswith('<|', i) or buf.startswith('<atem:', i) or buf.startswith('</atem:', i):
                return 'abort', i
            # Hold back if '<' near end could start '<|' or '<atem:' or '</atem:'
            tail = buf[i:]
            if any(t.startswith(tail) for t in ('<|', '<atem:', '</atem:')):
                return 'wait', 0
            return 'abort', i
        i += 1
    return 'wait', 0


def _strip_partial_tag_tail(text, include_atem=False):
    """Strip any trailing partial Muse-Glimmer control tag ('<|...') or ATEM tag ('<atem...', '</atem...') at EOF."""
    p = text.rfind('<')
    if p == -1:
        return text
    tail = text[p:]
    delims = _ALL_HEADER_TAGS + ((ATEM_OPEN, ATEM_CLOSE, INVOKE_OPEN, INVOKE_CLOSE, PARAM_OPEN, PARAM_CLOSE)
                                 if include_atem else ())
    if len(tail) >= 2 and _is_prefix_of_any(tail, delims):
        return text[:p]
    return text


def _is_partial_ctrl_or_atem(text, include_atem=False):
    if len(text) < 2:
        return False
    delims = _ALL_HEADER_TAGS + ((ATEM_OPEN, ATEM_CLOSE, INVOKE_OPEN, INVOKE_CLOSE, PARAM_OPEN, PARAM_CLOSE)
                                 if include_atem else ())
    return _is_prefix_of_any(text, delims)


class MuseGlimmerOutputParser:
    """Incremental Channel / ATEM output parser matching OutputParser's exact API."""

    def __init__(self, tools=None, thinking=True, parse_tools=True, parallel=True, think_open=False):
        self.toolset = tools if isinstance(tools, ToolSet) else ToolSet(tools)
        self.thinking = bool(thinking)
        self.parse_tools = bool(parse_tools) and bool(self.toolset)
        self.parallel = bool(parallel)
        self.state = S_HEADER
        self.buf = ''
        self.msg = ParsedMessage()
        self.notes = []
        self.events = []
        self.finished = False
        self._at_turn_start = True
        self._saw_start = False
        self._channel_recipient = ''
        self._in_fc = False
        self._need_r_sep = False
        self._need_c_sep = False
        self._call = None
        self._nargs = 0
        self._param = None
        self._out = []

    @property
    def message(self):
        return self.msg

    def result(self):
        return self.msg

    @property
    def held(self):
        return len(self.buf)

    # ------------------------------------------------------------------------------------------- emit helpers
    def _emit_text(self, kind, text):
        if not text:
            return
        if kind == 'reasoning':
            if self._need_r_sep:
                self._need_r_sep = False
                if self.msg.reasoning_content:
                    if self.msg.reasoning_content.endswith('\n\n'):
                        sep = ''
                    elif self.msg.reasoning_content.endswith('\n'):
                        sep = '\n'
                    else:
                        sep = '\n\n'
                    text = sep + text
            self.msg.reasoning_content += text
        else:
            if self._need_c_sep:
                self._need_c_sep = False
                if self.msg.order and self.msg.order[-1][0] == 'text' and self.msg.content:
                    if self.msg.content.endswith('\n\n'):
                        sep = ''
                    elif self.msg.content.endswith('\n'):
                        sep = '\n'
                    else:
                        sep = '\n\n'
                    text = sep + text
            self.msg.content += text
            if self.msg.order and self.msg.order[-1][0] == 'text':
                self.msg.order[-1][1] += text
            else:
                self.msg.order.append(['text', text])
        if self._out and self._out[-1][0] == kind:
            self._out[-1] = (kind, self._out[-1][1] + text)
        else:
            self._out.append((kind, text))

    def _emit_args(self, text):
        if not text:
            return
        self._call.arguments += text
        i = len(self.msg.tool_calls) - 1
        if self._out and self._out[-1][0] == 'tool_args' and self._out[-1][1] == i:
            self._out[-1] = ('tool_args', i, self._out[-1][2] + text)
        else:
            self._out.append(('tool_args', i, text))

    def _start_call(self, raw_name):
        name = self.toolset.resolve(raw_name)
        if name != raw_name:
            self.notes.append(f'tool name {raw_name!r} -> {name!r}')
        if name not in self.toolset.params:
            self.notes.append(f'undeclared tool {name!r}')
        self._call = ToolCall(name, raw_name)
        self.msg.tool_calls.append(self._call)
        self.msg.order.append(['call', len(self.msg.tool_calls) - 1])
        self._out.append(('tool_start', len(self.msg.tool_calls) - 1, name))
        self._nargs = 0
        self._emit_args('{')

    def _end_call(self, complete=True):
        self._emit_args('}')
        self._call.complete = complete
        self._out.append(('tool_end', len(self.msg.tool_calls) - 1))
        self._call = None
        self._param = None

    def _key(self, name):
        sep = ',' if self._nargs else ''
        self._nargs += 1
        return sep + json.dumps(name, ensure_ascii=False) + ':'

    def _enter_channel(self, recipient):
        rec = recipient.strip(WS)
        low = rec.lower()
        self._at_turn_start = False
        self._saw_start = False
        self._channel_recipient = rec
        if not self.parallel and self.msg.tool_calls and low not in ('self', 'commentary', 'user', ''):
            self.notes.append('parallel_tool_calls=false: subsequent tool call dropped')
            self.buf = ''
            self.state = S_DONE
            return
        if low == 'self':
            if self.thinking:
                self._need_r_sep = bool(self.msg.reasoning_content)
                self.state = S_REASONING
            else:
                self._need_c_sep = bool(self.msg.order and self.msg.order[-1][0] == 'text')
                self.state = S_CONTENT
        elif low in ('commentary', 'user', ''):
            self._need_c_sep = bool(self.msg.order and self.msg.order[-1][0] == 'text')
            self.state = S_CONTENT
        elif self.parse_tools:
            self.state = S_TOOL_OPEN
        else:
            self._need_c_sep = bool(self.msg.order and self.msg.order[-1][0] == 'text')
            self.state = S_CONTENT

    def _consume_ctrl(self, tag):
        if tag == EOM_TAG:
            self._at_turn_start = False
            self._saw_start = False
            self.state = S_HEADER
        elif tag == START_TAG:
            self._at_turn_start = False
            self._saw_start = True
            self.state = S_HEADER
        else:  # EOT_TAG or END_TEXT_TAG
            self.buf = ''
            self.state = S_DONE

    # ------------------------------------------------------------------------------------------- public API
    def feed(self, text):
        if self.finished:
            raise RuntimeError('feed() after finish()')
        if text:
            self.buf += text
            self._run(final=False)
        out, self._out = self._out, []
        self.events.extend(out)
        return out

    def finish(self):
        if not self.finished:
            self.finished = True
            self._run(final=True)
            self._close()
        out, self._out = self._out, []
        self.events.extend(out)
        return out

    # ------------------------------------------------------------------------------------------- state machine
    def _run(self, final):
        while True:
            before = (self.state, len(self.buf), self._saw_start)
            self._step(final)
            if (self.state, len(self.buf), self._saw_start) == before:
                return

    def _step(self, final):
        st, buf = self.state, self.buf
        if st == S_DONE:
            self.buf = ''
            return

        if st == S_HEADER:
            self._step_header(buf, final)
            return

        if st == S_REASONING:
            pos, d = _hold_point(buf, _CTRL_TAGS)
            if final and d is None:
                clean = _strip_partial_tag_tail(buf, include_atem=False)
                self._emit_text('reasoning', clean)
                self.buf = ''
                return
            if pos > 0:
                self._emit_text('reasoning', buf[:pos])
                self.buf = buf[pos:]
            if d is not None:
                self.buf = self.buf[len(d):]
                self._consume_ctrl(d)
            return

        if st == S_CONTENT:
            delims = _CTRL_TAGS + (ATEM_OPEN,) if self.parse_tools else _CTRL_TAGS
            pos, d = _hold_point(buf, delims)
            if final and d is None:
                clean = _strip_partial_tag_tail(buf, include_atem=self.parse_tools)
                self._emit_text('content', clean)
                self.buf = ''
                return
            if pos > 0:
                self._emit_text('content', buf[:pos])
                self.buf = buf[pos:]
            if d == ATEM_OPEN:
                self.buf = self.buf[len(ATEM_OPEN):]
                self._channel_recipient = ''
                self._in_fc = True
                self.state = S_INVOKE_SEEK
            elif d is not None:
                self.buf = self.buf[len(d):]
                self._consume_ctrl(d)
            return

        if st == S_TOOL_OPEN:
            i = _ws(buf, 0)
            rest = buf[i:]
            if rest.startswith(ATEM_OPEN):
                self.buf = rest[len(ATEM_OPEN):]
                self._in_fc = True
                self.state = S_INVOKE_SEEK
            elif rest.startswith(INVOKE_OPEN):
                if len(rest) == len(INVOKE_OPEN) and not final:
                    return
                if len(rest) > len(INVOKE_OPEN) and rest[len(INVOKE_OPEN)] in WS + '>':
                    self.notes.append('missing <atem:function_calls>')
                    self._in_fc = False
                    self.buf = rest
                    self.state = S_INVOKE_SEEK
                else:
                    self.notes.append('tool channel without a call: kept as content')
                    self.state = S_CONTENT
            elif rest.startswith(EOM_TAG):
                self.buf = rest[len(EOM_TAG):]
                self._consume_ctrl(EOM_TAG)
            elif rest.startswith(START_TAG):
                self.buf = rest[len(START_TAG):]
                self._consume_ctrl(START_TAG)
            elif rest.startswith(EOT_TAG):
                self.buf = ''
                self.state = S_DONE
            elif rest.startswith(END_TEXT_TAG):
                self.buf = ''
                self.state = S_DONE
            elif rest and not _is_prefix_of_any(rest, _TOOL_OPEN_PREFIXES):
                self.notes.append('tool channel without a call: kept as content')
                self._need_c_sep = bool(self.msg.order and self.msg.order[-1][0] == 'text')
                self.state = S_CONTENT
            elif final:
                if rest and not _is_partial_ctrl_or_atem(rest, include_atem=True):
                    self.notes.append('tool channel without a call: kept as content')
                    self._need_c_sep = bool(self.msg.order and self.msg.order[-1][0] == 'text')
                    self.state = S_CONTENT
                else:
                    self.buf = ''
            return

        if st == S_INVOKE_SEEK:
            i = _ws(buf, 0)
            rest = buf[i:]
            if rest.startswith(INVOKE_OPEN):
                if len(rest) == len(INVOKE_OPEN) and not final:
                    self.buf = rest
                    return
                if len(rest) > len(INVOKE_OPEN) and rest[len(INVOKE_OPEN)] in WS + '>':
                    if not self.parallel and self.msg.tool_calls:
                        self.notes.append('parallel_tool_calls=false: subsequent tool call dropped')
                        self.buf = ''
                        self.state = S_DONE
                        return
                    self.buf = rest[len(INVOKE_OPEN):]
                    self.state = S_INVOKE_ATTR
                else:
                    self.notes.append('text inside <atem:function_calls> dropped')
                    j = rest.find('<', 1)
                    self.buf = rest[j:] if j != -1 else ''
            elif rest.startswith(ATEM_CLOSE):
                self.buf = rest[len(ATEM_CLOSE):]
                self._in_fc = False
                self.state = S_TOOL_AFTER
            elif rest.startswith(EOM_TAG):
                if self._in_fc:
                    self.notes.append('missing </atem:function_calls>')
                    self._in_fc = False
                self.buf = rest[len(EOM_TAG):]
                self._consume_ctrl(EOM_TAG)
            elif rest.startswith(START_TAG):
                if self._in_fc:
                    self.notes.append('missing </atem:function_calls>')
                    self._in_fc = False
                self.buf = rest[len(START_TAG):]
                self._consume_ctrl(START_TAG)
            elif rest.startswith(EOT_TAG) or rest.startswith(END_TEXT_TAG):
                if self._in_fc:
                    self.notes.append('missing </atem:function_calls>')
                    self._in_fc = False
                self.buf = ''
                self.state = S_DONE
            elif rest and not _is_prefix_of_any(rest, _INVOKE_SEEK_PREFIXES):
                self.notes.append('text inside <atem:function_calls> dropped')
                j = rest.find('<', 1)
                self.buf = rest[j:] if j != -1 else ''
            else:
                self.buf = rest
            return

        if st == S_INVOKE_ATTR:
            status, pos = _find_tag_close(buf, MAX_NAME + 64)
            if status == 'wait':
                return
            if status == 'abort':
                self.notes.append('malformed <atem:invoke: dropped')
                self.buf = buf[pos:]
                self.state = S_INVOKE_SEEK
                return
            attr_text = buf[:pos]
            self.buf = buf[pos + 1:]
            raw_name = _extract_name_attr(attr_text)
            if not raw_name:
                if self._channel_recipient and self._channel_recipient.lower() not in ('tool', 'self', 'commentary', 'user'):
                    raw_name = self._channel_recipient
                    self.notes.append('missing invoke name attribute: used channel recipient')
                else:
                    self.notes.append('malformed <atem:invoke> without a name')
                    self.state = S_INVOKE_SEEK
                    return
            self._start_call(raw_name)
            self.state = S_PARAM_SEEK
            return

        if st == S_PARAM_SEEK:
            i = _ws(buf, 0)
            rest = buf[i:]
            if rest.startswith(PARAM_OPEN):
                if len(rest) == len(PARAM_OPEN) and not final:
                    self.buf = rest
                    return
                if len(rest) > len(PARAM_OPEN) and rest[len(PARAM_OPEN)] in WS + '>':
                    self.buf = rest[len(PARAM_OPEN):]
                    self.state = S_PARAM_ATTR
                else:
                    self.notes.append('text inside <atem:invoke> dropped')
                    j = rest.find('<', 1)
                    self.buf = rest[j:] if j != -1 else ''
            elif rest.startswith(INVOKE_CLOSE):
                self.buf = rest[len(INVOKE_CLOSE):]
                self._end_call(complete=True)
                self.state = S_INVOKE_SEEK if self._in_fc else S_TOOL_AFTER
            elif rest.startswith(ATEM_CLOSE):
                self.notes.append('missing </atem:invoke>')
                self.buf = rest[len(ATEM_CLOSE):]
                self._end_call(complete=True)
                self._in_fc = False
                self.state = S_TOOL_AFTER
            elif rest.startswith(INVOKE_OPEN):
                if len(rest) == len(INVOKE_OPEN) and not final:
                    self.buf = rest
                    return
                self.notes.append('missing </atem:invoke>')
                self._end_call(complete=True)
                self.buf = rest
                self.state = S_INVOKE_SEEK
            elif rest.startswith(EOM_TAG):
                self.notes.append('missing </atem:invoke>')
                self._end_call(complete=False)
                self._in_fc = False
                self.buf = rest[len(EOM_TAG):]
                self._consume_ctrl(EOM_TAG)
            elif rest.startswith(START_TAG):
                self.notes.append('missing </atem:invoke>')
                self._end_call(complete=False)
                self._in_fc = False
                self.buf = rest[len(START_TAG):]
                self._consume_ctrl(START_TAG)
            elif rest.startswith(EOT_TAG) or rest.startswith(END_TEXT_TAG):
                self.notes.append('missing </atem:invoke>')
                self._end_call(complete=False)
                self._in_fc = False
                self.buf = ''
                self.state = S_DONE
            elif rest and not _is_prefix_of_any(rest, _PARAM_SEEK_PREFIXES):
                self.notes.append('text inside <atem:invoke> dropped')
                j = rest.find('<', 1)
                self.buf = rest[j:] if j != -1 else ''
            else:
                self.buf = rest
            return

        if st == S_PARAM_ATTR:
            status, pos = _find_tag_close(buf, MAX_NAME + 64)
            if status == 'wait':
                return
            if status == 'abort':
                if pos > MAX_NAME + 64:
                    self.notes.append('parameter name too long: dropped')
                else:
                    self.notes.append('unterminated <atem:parameter: dropped')
                self.buf = buf[pos:]
                self.state = S_PARAM_SEEK
                return
            attr_text = buf[:pos]
            self.buf = buf[pos + 1:]
            name = _extract_name_attr(attr_text)
            if name is None or not name:
                self.notes.append('malformed <atem:parameter> without a name')
                self.state = S_PARAM_SEEK
                return
            if self._call.name in self.toolset.params and name not in self.toolset.params[self._call.name]:
                self.notes.append(f'undeclared parameter {name!r}')
            types = self.toolset.types(self._call.name, name)
            self._param = (name, types)
            if types == frozenset((T_STR,)):
                self._emit_args(self._key(name) + '"')
            self.state = S_PARAM_VALUE
            return

        if st == S_PARAM_VALUE:
            end, resume, decided, ctrl_tag = self._value_end(buf, final)
            name, types = self._param
            stream = types == frozenset((T_STR,))
            if ctrl_tag is not None:
                # Message / turn ended abruptly inside an unclosed parameter value
                val_prefix = buf[:end]
                if stream:
                    self._emit_args(_jesc(val_prefix) + '"')
                else:
                    self.notes.append(f'parameter {name!r} cut off: dropped')
                self._call.cut = True
                self._end_call(complete=False)
                self._in_fc = False
                self.buf = buf[resume:]
                self._consume_ctrl(ctrl_tag)
                return
            if end is None:
                if stream and decided > 0:
                    self._emit_args(_jesc(buf[:decided]))
                    self.buf = buf[decided:]
                return
            value = buf[:end]
            if stream:
                self._emit_args(_jesc(value) + '"')
            else:
                text, lenient = coerce_atem_value(value, types)
                if lenient:
                    self.notes.append(f'parameter {name!r}: value coerced')
                self._emit_args(self._key(name) + text)
            self._param = None
            self.buf = buf[resume:]
            self.state = S_PARAM_SEEK
            return

        if st == S_TOOL_AFTER:
            if not self.parallel and self.msg.tool_calls:
                if buf.strip(WS):
                    self.notes.append('parallel_tool_calls=false: output after the first call dropped')
                self.buf = ''
                self.state = S_DONE
                return
            i = _ws(buf, 0)
            rest = buf[i:]
            if rest.startswith(EOM_TAG):
                self.buf = rest[len(EOM_TAG):]
                self._consume_ctrl(EOM_TAG)
            elif rest.startswith(START_TAG):
                self.buf = rest[len(START_TAG):]
                self._consume_ctrl(START_TAG)
            elif rest.startswith(EOT_TAG) or rest.startswith(END_TEXT_TAG):
                self.buf = ''
                self.state = S_DONE
            elif rest.startswith(ATEM_OPEN):
                self.buf = rest[len(ATEM_OPEN):]
                self._in_fc = True
                self.state = S_INVOKE_SEEK
            elif rest.startswith(INVOKE_OPEN):
                if len(rest) == len(INVOKE_OPEN) and not final:
                    self.buf = rest
                    return
                if len(rest) > len(INVOKE_OPEN) and rest[len(INVOKE_OPEN)] in WS + '>':
                    self.buf = rest
                    self.state = S_INVOKE_SEEK
                else:
                    self.notes.append('text after tool calls: kept as content')
                    self.buf = rest
                    self.state = S_CONTENT
            elif rest and not _is_prefix_of_any(rest, _TOOL_AFTER_PREFIXES):
                self.notes.append('text after tool calls: kept as content')
                self.buf = rest
                self.state = S_CONTENT
            elif final:
                if rest and not _is_partial_ctrl_or_atem(rest, include_atem=True):
                    self.notes.append('text after tool calls: kept as content')
                    self.buf = rest
                    self.state = S_CONTENT
                else:
                    self.buf = ''
            else:
                self.buf = rest
            return

    def _step_header(self, buf, final):
        if self._saw_start:
            # Already consumed '<|start|>': read header up to '<|message|>' (or another control tag)
            pos, d = _hold_point(buf, (MSG_TAG,) + _CTRL_TAGS)
            if d == MSG_TAG:
                hdr = buf[:pos].strip(WS)
                self.buf = buf[pos + len(MSG_TAG):]
                m = _HEADER_AFTER_START_RE.match(hdr)
                rec = (m.group(1) or '').strip(WS) if m else ''
                self._enter_channel(rec or 'user')
                return
            if d is not None:
                # Another control tag before <|message|>: drop malformed empty header
                self.notes.append('incomplete channel header before control tag: dropped')
                self.buf = buf[pos + len(d):]
                self._consume_ctrl(d)
                return
            if '\n' in buf or '\r' in buf or len(buf) > MAX_NAME + 64:
                nl = min((p for p in (buf.find('\n'), buf.find('\r')) if p != -1), default=len(buf))
                hdr = buf[:nl].strip(WS)
                m = _HEADER_AFTER_START_RE.match(hdr)
                if m and m.group(1) is not None and m.group(1).strip(WS):
                    self.notes.append('missing <|message|> after channel header')
                    self.buf = buf[nl + (1 if nl < len(buf) else 0):]
                    self._enter_channel(m.group(1).strip(WS))
                else:
                    self.notes.append('malformed channel header: dropped')
                    self.buf = ''
                    self._saw_start = False
                return
            if final:
                # Truncated mid-header after <|start|>: never leak
                self.buf = ''
                self._saw_start = False
            return

        # Not after '<|start|>': either at start of turn (prompt ended '<|start|>assistant') or right after '<|eom|>'
        i = _ws(buf, 0)
        rest = buf[i:]
        if not rest:
            if final and not self._at_turn_start:
                self.buf = ''
            return

        if rest.startswith(START_TAG):
            self.buf = rest[len(START_TAG):]
            self._at_turn_start = False
            self._saw_start = True
            return
        if rest.startswith(MSG_TAG):
            self.buf = rest[len(MSG_TAG):]
            self._enter_channel('user')
            return
        if rest.startswith(EOM_TAG):
            self.buf = rest[len(EOM_TAG):]
            self._at_turn_start = False
            return
        if rest.startswith(EOT_TAG) or rest.startswith(END_TEXT_TAG):
            self.buf = ''
            self.state = S_DONE
            return
        if self.parse_tools and rest.startswith(ATEM_OPEN):
            self.buf = rest[len(ATEM_OPEN):]
            self._at_turn_start = False
            self._channel_recipient = ''
            self._in_fc = True
            self.state = S_INVOKE_SEEK
            return

        if rest.startswith('to='):
            pos, d = _hold_point(rest, (MSG_TAG,) + _CTRL_TAGS)
            if d == MSG_TAG:
                rec = rest[3:pos].strip(WS)
                self.buf = rest[pos + len(MSG_TAG):]
                self._enter_channel(rec or 'user')
                return
            if d is not None:
                self.notes.append('incomplete channel header before control tag: dropped')
                self.buf = rest[pos + len(d):]
                self._consume_ctrl(d)
                return
            if '\n' in rest or '\r' in rest or len(rest) > MAX_NAME + 32:
                nl = min((p for p in (rest.find('\n'), rest.find('\r')) if p != -1), default=len(rest))
                cand = rest[3:nl].strip(WS)
                low = cand.lower()
                if low in ('self', 'commentary', 'user', 'tool') or cand in self.toolset.params:
                    self.notes.append('missing <|message|> after channel header')
                    self.buf = rest[nl + (1 if nl < len(rest) else 0):]
                    self._enter_channel(cand)
                elif self._at_turn_start:
                    # Plain text that happened to start with 'to=...'
                    self._at_turn_start = False
                    self.state = S_CONTENT
                else:
                    self.notes.append('malformed channel header after <|eom|>: dropped')
                    self.buf = rest[nl + (1 if nl < len(rest) else 0):]
                return
            if final:
                # Truncated mid-'to=<recipient>' header: never leak
                self.buf = ''
            return

        # Check if `rest` could still become a header token ('to=', '<|start|>', '<|message|>', etc.)
        prefixes = ('to=',) + _ALL_HEADER_TAGS + ((ATEM_OPEN,) if self.parse_tools else ())
        if _is_prefix_of_any(rest, prefixes):
            if not final:
                return
            if _is_partial_ctrl_or_atem(rest, include_atem=self.parse_tools):
                self.buf = ''
                return
            # Very short plain text at turn start like "t" or "to" (not "to=" and not "<|...")
            if self._at_turn_start:
                self._at_turn_start = False
                self.state = S_CONTENT
                return
            self.buf = ''
            return

        # Definitely not a channel header: plain-text fallback
        if self._at_turn_start:
            self._at_turn_start = False
            self.state = S_CONTENT
        else:
            self.notes.append('missing channel header after <|eom|>: kept as content')
            self.buf = rest
            self._need_c_sep = bool(self.msg.order and self.msg.order[-1][0] == 'text')
            self.state = S_CONTENT

    def _value_end(self, buf, final):
        """(end, resume, decided, ctrl_tag) for an ATEM parameter value.

        Preserves exact whitespace and newlines inside the value (no stripping).
        """
        cpos, ctag = _hold_point(buf, _CTRL_TAGS)
        i = 0
        while True:
            q = buf.find(PARAM_CLOSE, i)
            if q == -1 or (ctag is not None and cpos < q):
                break
            after = buf[q + len(PARAM_CLOSE):]
            r = after.lstrip(WS)
            if any(r.startswith(w) for w in _ATEM_VALUE_FOLLOW):
                return q, q + len(PARAM_CLOSE), q, None
            if not final and (not r or _is_prefix_of_any(r, _ATEM_VALUE_FOLLOW)):
                return None, None, q, None
            if final and not r:
                return q, q + len(PARAM_CLOSE), q, None
            i = q + 1
        if ctag is not None:
            return cpos, cpos + len(ctag), cpos, ctag
        pos, _ = _hold_point(buf[i:], (PARAM_CLOSE,) + _CTRL_TAGS)
        return None, None, i + pos, None

    def _close(self):
        if self.state == S_PARAM_VALUE and self._call is not None:
            name, types = self._param
            tail = _strip_partial_tag_tail(self.buf, include_atem=True)
            if types == frozenset((T_STR,)):
                if tail:
                    self._emit_args(_jesc(tail))
                self._emit_args('"')
            else:
                self.notes.append(f'parameter {name!r} cut off: dropped')
            self._call.cut = True
            self.buf = ''
            self.state = S_PARAM_SEEK
        if self._call is not None:
            self.notes.append('tool call cut off: closed')
            self._end_call(complete=False)
        self.buf = ''


def parse_muse_text(text, tools=None, thinking=True, parse_tools=True, parallel=True):
    """One-shot Channel / ATEM parse helper."""
    p = MuseGlimmerOutputParser(tools, thinking=thinking, parse_tools=parse_tools, parallel=parallel)
    p.feed(text)
    p.finish()
    return p.result()
