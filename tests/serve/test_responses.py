"""CPU unit & mock HTTP E2E tests for OpenAI /v1/responses and /muse-code/models (#522).

Self-contained (no torch, no GPU, no model weights on disk): exercises normalize.openai_responses_to_template,
deltas.ResponsesStream / openai_response_object, and K3Server + MockSession + ScriptedEngine with a compact
Muse-Glimmer-compatible template and byte tokenizer.

Run:  HIP_VISIBLE_DEVICES= python -I tests/serve/test_responses.py
"""
import copy
import http.client
import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.join(ROOT, 'python') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'python'))

from caminus.serve import deltas as D  # noqa: E402
from caminus.serve import normalize as N  # noqa: E402
from caminus.serve import template as TPL  # noqa: E402
from caminus.serve.engine import MockSession  # noqa: E402
from caminus.serve.mock_engine import MockEngine, ScriptedEngine  # noqa: E402
from caminus.serve.server import K3Server  # noqa: E402
from caminus.serve.tokenizer import StreamDecoder, unmark  # noqa: E402
from caminus.serve.toolparse import ParsedMessage, ToolCall, detect_parser_format, make_output_parser  # noqa: E402

EMBEDDED_MUSE_TEMPLATE = r"""{%- macro esc(s) -%}{{ (s if s is string else s | string).replace('<|', '< |') }}{%- endmacro -%}
{%- macro esc_attr(s) -%}{{ (s if s is string else s | string).replace('&', '&amp;').replace('"', '&quot;').replace("'", '&#39;').replace('<', '&lt;').replace('>', '&gt;') }}{%- endmacro -%}
{%- set reasoning_effort_map = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512} -%}
{%- set effort_key = reasoning_effort if (reasoning_effort is defined and reasoning_effort in reasoning_effort_map) else 'xhigh' -%}
{{- bos_token -}}
{{- '<|start|>system<|message|>' -}}
{%- for m in messages if m.role in ['system', 'developer'] -%}{{ esc(m.content) }}{%- if not loop.last -%}{{- '\n' -}}{%- endif -%}{%- endfor -%}
{{- '\nReasoning strength: ' ~ reasoning_effort_map[effort_key] ~ '.' -}}
{%- if tools is defined and tools -%}
{{- '\nTools:\n' -}}
{%- for t in tools -%}
{%- if t.type == 'namespace' -%}{{- 'namespace:' ~ esc(t.name) ~ '\n' -}}{%- for m in t.tools or [] -%}{{- '  fn:' ~ esc(m.function.name if m.function is defined else m.name) ~ '\n' -}}{%- endfor -%}{%- else -%}{{- 'fn:' ~ esc(t.function.name) ~ '\n' -}}{%- endif -%}
{%- endfor -%}
{%- endif -%}
{{- '<|eot|>' -}}
{%- for m in messages -%}
{%- if m.role == 'user' -%}
{{- '<|start|>user<|message|>' ~ esc(m.content) ~ '<|eot|>' -}}
{%- elif m.role == 'assistant' -%}
{%- generation -%}
{%- if m.reasoning_content is defined and m.reasoning_content -%}
{{- '<|start|>assistant to=self<|message|>' ~ esc(m.reasoning_content) ~ '<|eom|>' -}}
{%- endif -%}
{%- if m.tool_calls is defined and m.tool_calls -%}
{%- if m.content -%}
{{- '<|start|>assistant to=commentary<|message|>' ~ esc(m.content) ~ '<|eom|>' -}}
{%- endif -%}
{%- for tc in m.tool_calls -%}
{%- set fn = tc.function -%}
{{- '<|start|>assistant to=' ~ esc(fn.name) ~ '<|message|><atem:function_calls>\n<atem:invoke name="' ~ esc_attr(fn.name) ~ '">\n' -}}
{%- for k, v in fn.arguments.items() -%}
{{- '<atem:parameter name="' ~ esc_attr(k) ~ '">' ~ (v if v is string else (v | tojson)) ~ '</atem:parameter>\n' -}}
{%- endfor -%}
{{- '</atem:invoke>\n</atem:function_calls>' ~ ('<|eot|>' if loop.last else '<|eom|>') -}}
{%- endfor -%}
{%- else -%}
{{- '<|start|>assistant to=user<|message|>' ~ esc(m.content or '') ~ '<|eot|>' -}}
{%- endif -%}
{%- endgeneration -%}
{%- elif m.role == 'tool' -%}
{%- set ns = namespace(tname=m.name if (m.name is defined and m.name) else '') -%}
{%- if not ns.tname and (m.tool_call_id is defined and m.tool_call_id) -%}
{%- for prev in messages[:loop.index0] -%}
{%- if prev.role == 'assistant' and prev.tool_calls is defined and prev.tool_calls -%}
{%- for tc in prev.tool_calls -%}
{%- if tc.id == m.tool_call_id -%}{%- set ns.tname = tc.function.name -%}{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{{- '<|start|>' ~ esc(ns.tname or 'tool') ~ ' to=assistant<|message|>' ~ esc(m.content) ~ '<|eot|>' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|start|>assistant' -}}
{%- endif -%}"""

MUSE_TOOLS_FLAT = [
    {
        'type': 'namespace',
        'name': 'muse',
        'description': 'Workspace tools.',
        'tools': [
            {
                'type': 'function',
                'name': 'read_file',
                'description': 'Read a file.',
                'parameters': {
                    'type': 'object',
                    'properties': {'path': {'type': 'string'}, 'limit': {'type': 'integer'}},
                    'required': ['path'],
                },
            },
            {
                'type': 'function',
                'name': 'list_dir',
                'description': 'List a directory.',
                'parameters': {
                    'type': 'object',
                    'properties': {'dir': {'type': 'string'}},
                    'required': ['dir'],
                },
            },
        ],
    }
]


class _VocabStub:
    def __init__(self, template, tokens):
        self.chat_template = template
        self.tokens = list(tokens)
        self.meta = {}


class _MiniMuseTokenizer:
    BOS_ID = 256
    EOS_TEXT_ID = 257
    EOM_ID = 258
    EOT_ID = 259
    PAD_ID = 260
    START_ID = 261
    MSG_ID = 262

    def __init__(self, chat_template=EMBEDDED_MUSE_TEMPLATE):
        self.engine = 'hf'
        self.control = {
            '<|begin_of_text|>': self.BOS_ID,
            '<|end_of_text|>': self.EOS_TEXT_ID,
            '<|eom|>': self.EOM_ID,
            '<|eot|>': self.EOT_ID,
            '<|finetune_right_pad|>': self.PAD_ID,
            '<|start|>': self.START_ID,
            '<|message|>': self.MSG_ID,
        }
        self.user_defined = {}
        self.special = dict(self.control)
        self.special_ids = set(self.special.values())
        self.bos_id = self.BOS_ID
        self.eos_id = self.EOS_TEXT_ID
        self.eos_ids = (self.EOS_TEXT_ID, self.EOT_ID)
        self.n_vocab = 264
        self._bytes = [bytes([i]) for i in range(256)] + [b''] * 8
        for txt, tid in self.control.items():
            self._bytes[tid] = txt.encode('utf-8')
        self._re = re.compile('|'.join(re.escape(k) for k in sorted(self.control, key=len, reverse=True)))
        toks_str = [chr(i) if i < 128 else f'<0x{i:02X}>' for i in range(256)] + [''] * 8
        for txt, tid in self.control.items():
            toks_str[tid] = txt
        self.vocab = _VocabStub(chat_template, toks_str)

    def encode_plain(self, text):
        return list(text.encode('utf-8'))

    def encode(self, text, parse_special=True):
        if not parse_special:
            return self.encode_plain(text)
        out, pos = [], 0
        for m in self._re.finditer(text):
            if m.start() > pos:
                out.extend(self.encode_plain(text[pos:m.start()]))
            out.append(self.control[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self.encode_plain(text[pos:]))
        return out

    def encode_prompt(self, text):
        return self.encode(unmark(text), parse_special=True)

    def encode_prompt_cuts(self, marked_text, cuts):
        ids = self.encode_prompt(marked_text)
        out = []
        for c in cuts:
            t = self.encode_prompt(marked_text[:c])
            out.append(len(t) if ids[:len(t)] == t else None)
        return ids, out

    def token_bytes(self, i):
        return self._bytes[i]

    def decode_bytes(self, ids, skip_special=False):
        if skip_special:
            return b''.join(self._bytes[i] for i in ids if i not in self.special_ids)
        return b''.join(self._bytes[i] for i in ids)

    def decode(self, ids, skip_special=False):
        return self.decode_bytes(ids, skip_special).decode('utf-8', errors='replace')

    def stream_decoder(self, skip_special=False):
        return StreamDecoder(self, skip_special)


def _http_req(srv, method, path, body=None, timeout=60):
    c = http.client.HTTPConnection('127.0.0.1', srv.port, timeout=timeout)
    data = json.dumps(body).encode('utf-8') if body is not None else None
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    c.request(method, path, data, headers)
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, raw


def _parse_sse(raw):
    evs = []
    for block in raw.decode('utf-8').split('\n\n'):
        if not block.strip():
            continue
        ev, dl = None, []
        for line in block.split('\n'):
            if line.startswith(':'):
                continue
            elif line.startswith('event:'):
                ev = line[6:].strip()
            elif line.startswith('data:'):
                dl.append(line[5:].lstrip(' '))
        if dl or ev is not None:
            evs.append((ev, json.loads('\n'.join(dl))))
    return evs


class _SeqId:
    def __init__(self):
        self.n = 0

    def __call__(self, prefix):
        self.n += 1
        return f'{prefix}{self.n}'


# ==================================================================================================== normalize
class TestResponsesNormalize(unittest.TestCase):
    def test_instructions_and_string_input(self):
        n = N.openai_responses_to_template({
            'model': 'muse-glimmer-1.5-30b',
            'instructions': 'Be concise.',
            'input': 'Hello!',
        })
        self.assertEqual(n['messages'], [
            {'role': 'system', 'content': 'Be concise.'},
            {'role': 'user', 'content': 'Hello!'},
        ])
        self.assertIsNone(n['tools'])
        self.assertEqual(n['client_kwargs'], {})

    def test_coalescing_reasoning_message_and_parallel_calls(self):
        n = N.openai_responses_to_template({
            'model': 'muse-glimmer-1.5-30b',
            'instructions': 'Sys.',
            'tools': MUSE_TOOLS_FLAT,
            'input': [
                {'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': 'Dev.'}]},
                {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'Inspect repo.'}]},
                {
                    'type': 'reasoning',
                    'id': 'rs_1',
                    'summary': [{'type': 'summary_text', 'text': 'Short summary.'}],
                    'content': [{'type': 'reasoning_text', 'text': 'Full plan.'}],
                    'encrypted_content': 'opaque-blob',
                },
                {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Reading.'}]},
                {'type': 'function_call', 'id': 'fc_1', 'call_id': 'call_a',
                 'name': 'muse.read_file', 'arguments': '{"path": "a.py", "limit": 50}'},
                {'type': 'function_call', 'id': 'fc_2', 'call_id': 'call_b',
                 'name': 'muse.list_dir', 'arguments': '{"dir": "."}'},
                {'type': 'function_call_output', 'call_id': 'call_a',
                 'output': [{'type': 'input_text', 'text': 'print(1)\n'}]},
                {'type': 'function_call_output', 'call_id': 'call_b', 'output': 'a.py\n'},
                {'type': 'reasoning', 'id': 'rs_enc', 'summary': [], 'encrypted_content': 'only-encrypted'},
                {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Done.'}]},
                {'type': 'message', 'role': 'developer', 'content': 'Late reminder.'},
            ],
        })
        msgs = n['messages']
        self.assertEqual([m['role'] for m in msgs], ['system', 'system', 'user', 'assistant', 'tool', 'tool', 'assistant', 'user'])
        a1 = msgs[3]
        self.assertEqual(a1['reasoning_content'], 'Full plan.')
        self.assertEqual(a1['content'], 'Reading.')
        self.assertEqual(len(a1['tool_calls']), 2)
        self.assertEqual(a1['tool_calls'][0]['id'], 'call_a')
        self.assertEqual(a1['tool_calls'][0]['function'], {'name': 'muse.read_file', 'arguments': {'path': 'a.py', 'limit': 50}})
        self.assertEqual(a1['tool_calls'][1]['id'], 'call_b')
        self.assertEqual(a1['tool_calls'][1]['function'], {'name': 'muse.list_dir', 'arguments': {'dir': '.'}})
        self.assertEqual(msgs[4], {'role': 'tool', 'content': 'print(1)\n', 'tool_call_id': 'call_a'})
        self.assertEqual(msgs[5], {'role': 'tool', 'content': 'a.py\n', 'tool_call_id': 'call_b'})
        # Encrypted-only reasoning item produces no spurious empty reasoning_content
        self.assertNotIn('reasoning_content', msgs[6])
        self.assertEqual(msgs[6]['content'], 'Done.')
        # Flat member tools inside namespace are normalized to canonical OpenAI shape
        self.assertEqual(n['tools'][0]['type'], 'namespace')
        self.assertEqual(n['tools'][0]['tools'][0]['function']['name'], 'read_file')

    def test_summary_fallback_and_effort_mapping(self):
        cases = [
            ('none', {'enable_thinking': False}),
            ('minimal', {'reasoning_effort': 'low'}),
            ('low', {'reasoning_effort': 'low'}),
            ('medium', {'reasoning_effort': 'medium'}),
            ('high', {'reasoning_effort': 'high'}),
            ('xhigh', {'reasoning_effort': 'xhigh'}),
            ('max', {'reasoning_effort': 'xhigh'}),
            ('ultra', {'reasoning_effort': 'xhigh'}),
        ]
        for eff, want in cases:
            with self.subTest(effort=eff):
                n = N.openai_responses_to_template({
                    'input': [
                        {'type': 'reasoning', 'summary': [{'type': 'summary_text', 'text': 'Sum.'}]},
                        {'type': 'message', 'role': 'assistant', 'content': 'Hi.'},
                    ],
                    'reasoning': {'effort': eff, 'summary': 'auto'},
                })
                self.assertEqual(n['client_kwargs'], want)
                self.assertEqual(n['messages'][0]['reasoning_content'], 'Sum.')

    def test_tools_flat_and_skip_server_tools(self):
        tools = [
            {'type': 'web_search', 'search_context_size': 'low'},
            {'type': 'tool_search'},
            {'type': 'function', 'name': 'ping', 'description': 'Ping', 'parameters': {'type': 'object', 'properties': {}}},
            MUSE_TOOLS_FLAT[0],
        ]
        n = N.openai_responses_to_template({'input': 'hi', 'tools': tools})
        self.assertEqual(len(n['tools']), 2)
        self.assertEqual(n['tools'][0], {
            'type': 'function',
            'function': tools[2],
        })
        self.assertEqual(n['tools'][1]['type'], 'namespace')
        # Strict chat completions route still rejects unsupported server tools
        with self.assertRaises(N.RequestError):
            N.openai_chat_to_template({'messages': [{'role': 'user', 'content': 'hi'}], 'tools': [{'type': 'web_search'}]})

    def test_errors(self):
        bad_bodies = [
            None,
            [],
            {},
            {'input': []},
            {'instructions': 123, 'input': 'hi'},
            {'input': [{'type': 'message', 'role': 'wizard', 'content': 'x'}]},
            {'input': [{'type': 'message', 'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'x'}]}]},
            {'input': [{'type': 'image_generation_call'}]},
            {'input': [{'type': 'function_call', 'name': '', 'arguments': '{}'}]},
            {'input': [{'type': 'function_call', 'name': 'f', 'arguments': '{bad'}]},
            {'input': 'hi', 'tools': [{'type': 'function'}]},
            {'input': 'hi', 'tools': [{'type': 'namespace', 'tools': []}]},
            {'input': 'hi', 'tools': [{'type': 'namespace', 'name': 'ns', 'tools': [{'type': 'function'}]}]},
            {'input': 'hi', 'reasoning': 'high'},
            {'input': 'hi', 'reasoning': {'effort': 'extreme'}},
            {'previous_response_id': 'resp_123',
             'input': [{'type': 'function_call_output', 'call_id': 'call_1', 'output': 'ok'}]},
            {'conversation': 'conv_123', 'input': 'hi'},
        ]
        for b in bad_bodies:
            with self.subTest(body=repr(b)[:80]):
                with self.assertRaises(N.RequestError):
                    N.openai_responses_to_template(b)


# ==================================================================================================== deltas
class TestResponsesDeltas(unittest.TestCase):
    def test_stream_events_and_sequence_numbers(self):
        rs = D.ResponsesStream(resp_id='resp_t', model='muse-glimmer-1.5-30b', created_at=100, id_fn=_SeqId())
        evs = []
        evs.extend(rs.start())
        parser = make_output_parser('muse_glimmer', MUSE_TOOLS_FLAT)
        raw = (
            ' to=self<|message|>Plan it.<|eom|>'
            '<|start|>assistant to=commentary<|message|>Checking.<|eom|>'
            '<|start|>assistant to=muse.read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="muse.read_file">\n'
            '<atem:parameter name="path">foo.py</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eom|>'
            '<|start|>assistant to=muse.list_dir<|message|><atem:function_calls>\n'
            '<atem:invoke name="muse.list_dir">\n'
            '<atem:parameter name="dir">.</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls>'
        )
        for ch in raw:
            evs.extend(rs.events(parser.feed(ch)))
        evs.extend(rs.events(parser.finish()))
        usage = D.responses_usage(100, 40, 20, 5)
        evs.extend(rs.finish(stop='eos', usage=usage))

        self.assertEqual([e['sequence_number'] for e in evs], list(range(len(evs))))
        self.assertEqual(evs[0]['type'], 'response.created')
        self.assertEqual(evs[1]['type'], 'response.in_progress')
        self.assertEqual(evs[-1]['type'], 'response.completed')
        for k in ('parallel_tool_calls', 'tool_choice', 'tools'):
            self.assertIn(k, evs[0]['response'])
        for ev in evs:
            if ev['type'] in ('response.output_text.delta', 'response.output_text.done'):
                self.assertEqual(ev['logprobs'], [])
        final = evs[-1]['response']
        self.assertEqual(final['status'], 'completed')
        self.assertEqual(final['usage'], usage)
        types = [it['type'] for it in final['output']]
        self.assertEqual(types, ['reasoning', 'message', 'function_call', 'function_call'])
        self.assertEqual(final['output'][0]['summary'][0]['text'], 'Plan it.')
        self.assertEqual(final['output'][0]['content'][0]['text'], 'Plan it.')
        self.assertEqual(final['output'][1]['content'][0]['text'], 'Checking.')
        self.assertEqual(final['output'][2]['name'], 'muse.read_file')
        self.assertEqual(json.loads(final['output'][2]['arguments']), {'path': 'foo.py'})
        self.assertEqual(final['output'][3]['name'], 'muse.list_dir')
        self.assertEqual(json.loads(final['output'][3]['arguments']), {'dir': '.'})

    def test_incomplete_and_cut_call_withheld(self):
        c1 = ToolCall('muse.read_file')
        c1.arguments = '{"path": "a.py"}'
        c1.complete = True
        c1.cut = False
        c2 = ToolCall('muse.list_dir')
        c2.arguments = '{"dir": "x'
        c2.complete = False
        c2.cut = True
        msg = ParsedMessage()
        msg.reasoning_content = 'r'
        msg.content = 'c'
        msg.tool_calls = [c1, c2]
        msg.order = [['text', 'c'], ['call', 0], ['call', 1]]
        obj = D.openai_response_object(msg, 'muse-glimmer-1.5-30b', stop='length',
                                       usage=D.responses_usage(10, 0, 5, 1), id_fn=_SeqId())
        self.assertEqual(obj['status'], 'incomplete')
        self.assertEqual(obj['incomplete_details'], {'reason': 'max_output_tokens'})
        self.assertEqual([x['type'] for x in obj['output']], ['reasoning', 'message', 'function_call'])

        rs = D.ResponsesStream(model='muse-glimmer-1.5-30b', id_fn=_SeqId())
        evs = rs.start() + rs.finish(stop='length', usage=D.responses_usage(10, 0, 5, 0))
        self.assertEqual(evs[-1]['type'], 'response.incomplete')
        self.assertEqual(evs[-1]['response']['incomplete_details'], {'reason': 'max_output_tokens'})


# ==================================================================================================== HTTP E2E
class TestResponsesHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved_profiles = copy.deepcopy(TPL.MODEL_PROFILES)
        cls._saved_default = TPL.DEFAULT_MODEL
        cls.tok = _MiniMuseTokenizer()
        TPL.set_model_alias('muse-glimmer-1.5-30b', thinking=True,
                            effort_levels=('low', 'medium', 'high', 'xhigh'), default_effort='xhigh')
        cls.builder = TPL.PromptBuilder.from_tokenizer(cls.tok)
        cls.eng = ScriptedEngine(ntok=4)
        cls.sess = MockSession(cls.eng, max_ctx=16384, eos_ids=cls.tok.eos_ids)
        cls.log_dir = tempfile.mkdtemp(prefix='caminus-resp-test-')
        cls.srv = K3Server(cls.sess, cls.tok, port=0, log_dir=cls.log_dir, builder=cls.builder,
                           proc_name=None, model_alias='muse-glimmer-1.5-30b',
                           parser_format=detect_parser_format(cls.tok)).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()
        TPL.MODEL_PROFILES.clear()
        TPL.MODEL_PROFILES.update(cls._saved_profiles)
        TPL.DEFAULT_MODEL = cls._saved_default

    def _register(self, req_body, reply_text, model_override=None):
        norm = N.openai_responses_to_template(req_body)
        model = model_override or req_body.get('model') or 'muse-glimmer-1.5-30b'
        eff = norm['client_kwargs'].get('reasoning_effort')
        if eff and norm['client_kwargs'].get('enable_thinking') is not False and f'{model}-{eff}' in TPL.MODEL_PROFILES:
            model = f'{model}-{eff}'
        p = self.builder.build(norm['messages'], norm['tools'], model=model, client_kwargs=norm['client_kwargs'])
        r = self.tok.encode(reply_text)
        self.eng.register(p.ids, r)
        return p, r

    def test_muse_code_models_and_method_guards(self):
        st, _, raw = _http_req(self.srv, 'GET', '/muse-code/models')
        self.assertEqual(st, 200)
        body = json.loads(raw)
        self.assertEqual(body['object'], 'list')
        ids = [m['id'] for m in body['data']]
        self.assertIn('muse-glimmer-1.5-30b', ids)
        self.assertIn('muse-glimmer-1.5-30b-high', ids)
        first = body['data'][0]
        for k in ('id', 'object', 'owned_by', 'visibility', 'context_window', 'max_output_tokens'):
            self.assertIn(k, first)
        self.assertEqual(first['visibility'], 'public')
        self.assertEqual(first['context_window'], self.srv.max_ctx)
        self.assertEqual(_http_req(self.srv, 'POST', '/muse-code/models', {})[0], 405)
        self.assertEqual(_http_req(self.srv, 'GET', '/v1/responses')[0], 405)

    def test_plain_text_sync_and_stream_plus_extra_fields(self):
        for stream, path in ((False, '/v1/responses'), (True, '/responses')):
            req = {
                'model': 'muse-glimmer-1.5-30b',
                'instructions': f'Be concise. [stream={stream}]',
                'input': 'Say hello.',
                'stream': stream,
                'store': False,
                'include': ['reasoning.encrypted_content'],
                'prompt_cache_key': 'cache-key-1',
                'text': {'format': {'type': 'json_schema', 'name': 'x', 'schema': {'type': 'object'}}},
                'max_output_tokens': 128000,
                'temperature': 0.0,
            }
            p, r = self._register(req, ' to=user<|message|>Hello world!<|eot|>')
            st, _, raw = _http_req(self.srv, 'POST', path, req)
            self.assertEqual(st, 200, raw[:300])
            if not stream:
                j = json.loads(raw)
                self.assertEqual(j['object'], 'response')
                self.assertEqual(j['status'], 'completed')
                self.assertEqual(j['parallel_tool_calls'], True)
                self.assertEqual(j['tool_choice'], 'auto')
                self.assertEqual(j['tools'], [])
                self.assertEqual(j['output'][0]['type'], 'message')
                self.assertEqual(j['output'][0]['content'][0]['text'], 'Hello world!')
                self.assertEqual(j['usage']['input_tokens'], len(p.ids))
                self.assertEqual(j['usage']['output_tokens'], len(r))
                self.assertEqual(j['usage']['output_tokens_details']['reasoning_tokens'], 0)
            else:
                evs = _parse_sse(raw)
                self.assertEqual([e[1]['sequence_number'] for e in evs], list(range(len(evs))))
                self.assertEqual(evs[0][0], 'response.created')
                self.assertEqual(evs[-1][0], 'response.completed')
                for k in ('parallel_tool_calls', 'tool_choice', 'tools'):
                    self.assertIn(k, evs[0][1]['response'])
                for nm, payload in evs:
                    if nm in ('response.output_text.delta', 'response.output_text.done'):
                        self.assertEqual(payload['logprobs'], [])
                deltas = ''.join(e[1]['delta'] for e in evs if e[0] == 'response.output_text.delta')
                self.assertEqual(deltas, 'Hello world!')
                self.assertEqual(evs[-1][1]['response']['output'][0]['content'][0]['text'], 'Hello world!')

    def test_two_turn_reasoning_parallel_atem_tools_and_prefix_reuse(self):
        # Turn 1: reasoning + parallel ATEM calls into muse.* namespace
        req1 = {
            'model': 'muse-glimmer-1.5-30b',
            'instructions': 'Use tools. [two-turn]',
            'input': [{'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'Read a and list dir.'}]}],
            'tools': MUSE_TOOLS_FLAT,
            'reasoning': {'effort': 'high', 'summary': 'auto'},
            'stream': True,
            'store': False,
            'include': ['reasoning.encrypted_content'],
            'max_output_tokens': 128000,
            'temperature': 0.0,
        }
        reply1 = (
            ' to=self<|message|>Call read_file and list_dir.<|eom|>'
            '<|start|>assistant to=muse.read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="muse.read_file">\n'
            '<atem:parameter name="path">a.py</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls><|eom|>'
            '<|start|>assistant to=muse.list_dir<|message|><atem:function_calls>\n'
            '<atem:invoke name="muse.list_dir">\n'
            '<atem:parameter name="dir">.</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls><|eot|>'
        )
        p1, r1 = self._register(req1, reply1)
        st1, _, raw1 = _http_req(self.srv, 'POST', '/v1/responses', req1)
        self.assertEqual(st1, 200, raw1[:300])
        evs1 = _parse_sse(raw1)
        self.assertEqual([e[1]['sequence_number'] for e in evs1], list(range(len(evs1))))
        self.assertEqual(evs1[-1][0], 'response.completed')
        out1 = evs1[-1][1]['response']['output']
        self.assertEqual([it['type'] for it in out1], ['reasoning', 'function_call', 'function_call'])
        self.assertGreater(evs1[-1][1]['response']['usage']['output_tokens_details']['reasoning_tokens'], 0)
        for bad in ('<|start|>', '<|message|>', '<|eom|>', '<|eot|>', '<atem:'):
            self.assertNotIn(bad, out1[0]['summary'][0]['text'])

        # Turn 2: feed turn 1 output items back verbatim + function_call_outputs
        req2 = dict(req1, input=list(req1['input']) + out1 + [
            {'type': 'function_call_output', 'call_id': out1[1]['call_id'], 'output': 'print(42)\n'},
            {'type': 'function_call_output', 'call_id': out1[2]['call_id'], 'output': 'a.py\n'},
        ])
        reply2 = ' to=self<|message|>All set.<|eom|><|start|>assistant to=user<|message|>a.py prints 42.<|eot|>'
        p2, r2 = self._register(req2, reply2)
        st2, _, raw2 = _http_req(self.srv, 'POST', '/v1/responses', req2)
        self.assertEqual(st2, 200, raw2[:300])
        evs2 = _parse_sse(raw2)
        self.assertEqual(evs2[-1][0], 'response.completed')
        final2 = evs2[-1][1]['response']
        self.assertEqual(final2['output'][1]['content'][0]['text'], 'a.py prints 42.')
        # Exact append-only prefix reuse across turn 1 -> turn 2 (minus unfed EOS)
        self.assertEqual(final2['usage']['input_tokens_details']['cached_tokens'], len(p1.ids) + len(r1) - 1)
        self.assertEqual(final2['usage']['input_tokens'], len(p2.ids))
        self.assertEqual(final2['usage']['output_tokens'], len(r2))

    def test_effort_and_forced_tool_choice_and_incomplete(self):
        # reasoning.effort='minimal' maps to 'low' -> Reasoning strength: 8.
        req_min = {
            'model': 'muse-glimmer-1.5-30b',
            'input': 'Quick check.',
            'reasoning': {'effort': 'minimal'},
            'stream': False,
            'temperature': 0.0,
        }
        p_min, _ = self._register(req_min, ' to=self<|message|>ok<|eom|><|start|>assistant to=user<|message|>yes<|eot|>')
        self.assertIn('Reasoning strength: 8.', p_min.text)
        st, _, raw = _http_req(self.srv, 'POST', '/v1/responses', req_min)
        self.assertEqual(st, 200, raw[:300])
        self.assertEqual(json.loads(raw)['output'][1]['content'][0]['text'], 'yes')

        # reasoning.effort='none' turns thinking off cleanly
        req_none = {
            'model': 'muse-glimmer-1.5-30b',
            'input': 'No think.',
            'reasoning': {'effort': 'none'},
            'stream': False,
            'temperature': 0.0,
        }
        self._register(req_none, ' to=user<|message|>plain<|eot|>')
        st, _, raw = _http_req(self.srv, 'POST', '/v1/responses', req_none)
        self.assertEqual(st, 200, raw[:300])
        j_none = json.loads(raw)
        self.assertEqual(j_none['output'][0]['type'], 'message')

        # Flat Responses tool_choice: {'type': 'function', 'name': 'muse.read_file'}
        req_tc = {
            'model': 'muse-glimmer-1.5-30b',
            'input': 'Force read.',
            'tools': MUSE_TOOLS_FLAT,
            'tool_choice': {'type': 'function', 'name': 'muse.read_file'},
            'stream': False,
            'temperature': 0.0,
        }
        self._register(
            req_tc,
            ' to=self<|message|>forced<|eom|>'
            '<|start|>assistant to=muse.read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="muse.read_file">\n'
            '<atem:parameter name="path">forced.py</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eot|>',
        )
        st, _, raw = _http_req(self.srv, 'POST', '/v1/responses', req_tc)
        self.assertEqual(st, 200, raw[:300])
        calls = [x for x in json.loads(raw)['output'] if x['type'] == 'function_call']
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['name'], 'muse.read_file')
        self.assertEqual(json.loads(calls[0]['arguments']), {'path': 'forced.py'})

        # max_output_tokens cut -> status 'incomplete' + SSE response.incomplete
        eng_len = MockEngine(ntok=2, vocab=self.tok.n_vocab, eos_id=None, seed=7)
        sess_len = MockSession(eng_len, max_ctx=4096, eos_ids=self.tok.eos_ids)
        srv_len = K3Server(sess_len, self.tok, port=0, log_dir=self.log_dir, builder=self.builder,
                           proc_name=None, model_alias='muse-glimmer-1.5-30b',
                           parser_format=detect_parser_format(self.tok)).start()
        try:
            st, _, raw = _http_req(srv_len, 'POST', '/v1/responses', {
                'model': 'muse-glimmer-1.5-30b',
                'input': 'Cut short.',
                'max_output_tokens': 6,
                'stream': True,
                'temperature': 0.0,
            })
            self.assertEqual(st, 200, raw[:300])
            evs = _parse_sse(raw)
            self.assertEqual(evs[-1][0], 'response.incomplete')
            self.assertEqual(evs[-1][1]['response']['status'], 'incomplete')
            self.assertEqual(evs[-1][1]['response']['incomplete_details'], {'reason': 'max_output_tokens'})
        finally:
            srv_len.stop()

    def test_http_400_errors(self):
        for body in (
            {},
            {'input': []},
            {'input': 'hi', 'reasoning': {'effort': 'bogus'}},
            {'input': 'hi', 'tool_choice': 'required'},
            {'input': 'hi', 'tools': MUSE_TOOLS_FLAT, 'tool_choice': {'type': 'function', 'name': 'no.such'}},
            {'input': 'hi', 'text': 'not-an-object'},
            {'previous_response_id': 'resp_prev',
             'input': [{'type': 'function_call_output', 'call_id': 'call_1', 'output': 'ok'}]},
            {'conversation': 'conv_prev', 'input': 'hi'},
        ):
            with self.subTest(body=body):
                st, _, raw = _http_req(self.srv, 'POST', '/v1/responses', body)
                self.assertEqual(st, 400)
                if 'previous_response_id' in body:
                    self.assertIn('previous_response_id', json.loads(raw)['error']['message'])


if __name__ == '__main__':
    unittest.main()
