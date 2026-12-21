"""CPU unit & mock HTTP E2E test suite for Muse-Glimmer Channel/ATEM serving (#517).

Covers:
  1. ChatTemplate GenerationExtension (`{% generation %}...{% endgeneration %}`), bos_token binding
     (single BOS), reasoning_effort levels (low/medium/high/xhigh), OpenAI + Anthropic normalization
     with tool_call_id/name preservation, namespace tools, PromptBuilder.mark_cuts, model profiles,
     generation_config.json sampling defaults, and CLI eos_ids / --dflash recipe wiring.
     Also verifies byte-for-byte parity with transformers.apply_chat_template on the real on-disk
     Muse-Glimmer checkpoint when available (skipped cleanly in CI when absent).
  2. MuseGlimmerOutputParser incremental streaming semantics: to=self, to=commentary, to=user,
     parallel ATEM tool calls across <|eom|>, unstripped string whitespace/newlines, JSON/scalar
     schema coercion, HTML entity unescaping in XML attribute names only, ToolSet.resolve aliases,
     parallel_tool_calls=False, parse_tools=False, undeclared tools, cut/truncated calls, malformed
     XML recovery, plain-text fallback, >=120 randomized streaming chunking equivalence cases with
     OpenAI + Anthropic delta/message round-trips, zero control/ATEM tag leakage, and agentmon hooks.
  3. Mock HTTP E2E via K3Server + ScriptedEngine + MockSession: /v1/chat/completions (sync & SSE)
     and /v1/messages (sync & SSE) emitting real Muse-Glimmer channel + ATEM tokens across <|eom|>
     and stopping cleanly on <|eot|>, plus multi-turn tool follow-up and prefix reuse.
  4. Non-greedy sampling (temperature=1.0, top_p=0.95, top_k=64) DFlash-2 speculative verification
     CPU parity: MuseGlimmerDFlashSession == generate_plain token-for-token, candsample batched
     bitwise parity, MuseGlimmerServeSession EngineSession contract + run_generation + prefix reuse,
     and MuseGlimmerDFlashDrafter.inject() tap_buf layout handling.

Run:  HIP_VISIBLE_DEVICES= python -I tests/serve/test_muse_glimmer_parse.py
"""
import collections
import copy
import http.client
import json
import os
import random
import re
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.join(ROOT, 'python') not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, 'python'))

from caminus import arch  # noqa: E402
from caminus import ref_muse_glimmer as ref_mg  # noqa: E402
from caminus import ref_muse_glimmer_dflash as ref_df  # noqa: E402
from caminus.decode.dflash_mg import (  # noqa: E402
    MuseGlimmerDFlashDrafter,
    MuseGlimmerDFlashSession,
    MuseGlimmerServeSession,
    generate_plain,
)
from caminus.serve import agentmon  # noqa: E402
from caminus.serve import candsample as CS  # noqa: E402
from caminus.serve import cli as serve_cli  # noqa: E402
from caminus.serve import deltas as D  # noqa: E402
from caminus.serve import normalize as N  # noqa: E402
from caminus.serve import sampler as S  # noqa: E402
from caminus.serve import template as TPL  # noqa: E402
from caminus.serve.engine import MockSession, contract_problems  # noqa: E402
from caminus.serve.generate import TokenText, run_generation  # noqa: E402
from caminus.serve.mock_engine import ScriptedEngine  # noqa: E402
from caminus.serve.muse_parse import (  # noqa: E402
    ATEM_CLOSE,
    ATEM_OPEN,
    END_TEXT_TAG,
    EOM_TAG,
    EOT_TAG,
    INVOKE_CLOSE,
    INVOKE_OPEN,
    MSG_TAG,
    PARAM_CLOSE,
    PARAM_OPEN,
    START_TAG,
    MuseGlimmerOutputParser,
    coerce_atem_value,
    parse_muse_text,
)
from caminus.serve.server import K3Server  # noqa: E402
from caminus.serve.tokenizer import StreamDecoder, unmark  # noqa: E402
from caminus.serve.toolparse import (  # noqa: E402
    ALL_TYPES,
    T_ARR,
    T_BOOL,
    T_INT,
    T_NULL,
    T_NUM,
    T_OBJ,
    T_STR,
    ToolSet,
    detect_parser_format,
    make_output_parser,
    parse_text,
)


# ---------------------------------------------------------------------------------------------------- fixtures
# Minimal Muse-Glimmer-compatible chat template (always available in CI without external model weights).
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
{%- if t.type == 'namespace' -%}{{- 'namespace:' ~ esc(t.name) ~ '\n' -}}{%- else -%}{{- 'fn:' ~ esc(t.function.name) ~ '\n' -}}{%- endif -%}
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


SAMPLE_TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'read_file',
            'description': 'Read a file.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string'},
                    'start_line': {'type': 'integer'},
                    'limit': {'type': 'integer'},
                    'raw': {'type': 'boolean'},
                },
                'required': ['path'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'edit_file',
            'description': 'Edit a file.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string'},
                    'old_str': {'type': 'string'},
                    'new_str': {'type': 'string'},
                    'replace_all': {'type': 'boolean'},
                    'tags': {'type': 'array', 'items': {'type': 'string'}},
                    'meta': {'type': 'object'},
                    'ratio': {'type': 'number'},
                    'nullable': {'type': ['string', 'null']},
                    'any_val': {},
                },
                'required': ['path', 'old_str', 'new_str'],
            },
        },
    },
    {
        'type': 'namespace',
        'name': 'fs',
        'description': 'Filesystem tools.',
        'tools': [
            {
                'type': 'function',
                'function': {
                    'name': 'list_dir',
                    'description': 'List a directory.',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'dir': {'type': 'string'},
                            'recursive': {'type': 'boolean'},
                            'depth': {'type': 'integer'},
                        },
                        'required': ['dir'],
                    },
                },
            },
            {
                'type': 'function',
                'function': {
                    'name': 'stat_path',
                    'description': 'Stat a path.',
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'a&b': {'type': 'string'},
                            'x"y\'z': {'type': 'string'},
                        },
                    },
                },
            },
        ],
    },
]


class _VocabStub:
    def __init__(self, template, tokens=None, meta=None):
        self.chat_template = template
        self.tokens = list(tokens) if tokens is not None else []
        self.meta = dict(meta or {})


class MockMuseTokenizer:
    """Fast self-contained byte + Muse-Glimmer special-token tokenizer for CPU-only HTTP E2E tests.

    Token IDs mirror the real Muse-Glimmer special tokens (200000..200023) mapped cleanly into
    a compact vocabulary [0..263] (0..255 = raw UTF-8 bytes, 256..263 = Muse-Glimmer control tokens)
    so ScriptedEngine and K3Server run full HTTP E2E tests in milliseconds without weights on disk.
    """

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
        self.vocab = _VocabStub(chat_template, tokens=toks_str)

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


def _real_model_dir():
    """Return on-disk Muse-Glimmer model directory if present, else None (never hardcodes user paths)."""
    env = os.environ.get('CAMINUS_MUSE_GLIMMER_DIR', '').strip()
    candidates = [env] if env else []
    candidates.append(os.path.expanduser('~/.cache/huggingface/models/Muse-Glimmer-1.5-30B-INT4'))
    for p in candidates:
        if p and os.path.isfile(os.path.join(p, 'chat_template.jinja')) and os.path.isfile(os.path.join(p, 'tokenizer.json')):
            return p
    return None


def _http_request(srv, method, path, body=None, timeout=60):
    c = http.client.HTTPConnection('127.0.0.1', srv.port, timeout=timeout)
    data = json.dumps(body).encode('utf-8') if body is not None else None
    headers = {'Content-Type': 'application/json'} if data is not None else {}
    c.request(method, path, data, headers)
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, raw


def _parse_sse(data):
    events = []
    for block in data.decode('utf-8').split('\n\n'):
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
            events.append((ev, '\n'.join(dl)))
    return events


def _concat_events(events, n_calls):
    r = ''.join(e[1] for e in events if e[0] == 'reasoning')
    c = ''.join(e[1] for e in events if e[0] == 'content')
    args = collections.defaultdict(str)
    names = {}
    ends = []
    for e in events:
        if e[0] == 'tool_args':
            args[e[1]] += e[2]
        elif e[0] == 'tool_start':
            assert e[1] not in names, f'tool_start emitted twice for {e[1]}'
            names[e[1]] = e[2]
        elif e[0] == 'tool_end':
            ends.append(e[1])
    return r, c, [(names.get(i), args[i]) for i in range(n_calls)], ends


_FORBIDDEN_LEAKS = (
    START_TAG,
    MSG_TAG,
    EOM_TAG,
    EOT_TAG,
    END_TEXT_TAG,
    '<atem:',
    '</atem:',
    'to=self',
    'to=user',
    'to=commentary',
)


def _assert_no_leaks(test, text, where=''):
    for bad in _FORBIDDEN_LEAKS:
        test.assertNotIn(bad, text, f'leaked {bad!r} into {text!r} ({where})')


def _make_tiny_mg_pair(seed=41):
    """Fast tiny synthetic Muse-Glimmer target + official DFlash-2 assistant pair for CPU sampling parity."""
    rng = np.random.default_rng(seed)
    nl_tgt, nl_df = 4, 2
    D, ffn, nh, nkv, hd, vocab, W = 256, 512, 2, 2, 128, 128, 16
    block_size, rank, topk, ks, gs = 8, 32, 16, 2, 16
    tap_layers = (1, 3)
    layer_types = ['sliding_attention', 'sliding_attention', 'sliding_attention', 'full_attention']
    layer_rope_theta = [500000.0, 500000.0, 500000.0, 0.0]

    tgt_cfg = {
        'model_type': 'muse_glimmer',
        'architectures': ['MuseGlimmerForConditionalGeneration'],
        'text_config': {
            'model_type': 'muse_glimmer_text',
            'hidden_size': D,
            'intermediate_size': ffn,
            'num_hidden_layers': nl_tgt,
            'num_attention_heads': nh,
            'num_key_value_heads': nkv,
            'head_dim': hd,
            'vocab_size': vocab,
            'max_position_embeddings': 256,
            'sliding_window': W,
            'rms_norm_eps': 1e-5,
            'post_norm_eps': 1e-8,
            'qk_scale_factor': 3.87,
            'output_multiplier': 0.19611613513818404,
            'final_logit_softcapping': 20.0,
            'rope_parameters': {'rope_theta': 500000.0, 'rope_type': 'default'},
            'layer_types': layer_types,
            'layer_rope_theta': layer_rope_theta,
            'bos_token_id': 1,
            'eos_token_id': [2, 3],
            'pad_token_id': 0,
        },
    }
    asst_cfg = {
        'architectures': ['DFlash2DraftModel'],
        'model_type': 'qwen3',
        'hidden_size': D,
        'intermediate_size': ffn,
        'num_hidden_layers': nl_df,
        'num_attention_heads': nh,
        'num_key_value_heads': nkv,
        'head_dim': hd,
        'rms_norm_eps': 1e-5,
        'rope_parameters': {'rope_theta': 500000.0, 'rope_type': 'default'},
        'vocab_size': vocab,
        'sliding_window': W,
        'is_causal': False,
        'dflash_config': {
            'block_size': block_size,
            'mask_token_id': vocab - 1,
            'target_layer_ids': list(tap_layers),
            'conv_kernel_size': ks,
            'conv_group_size': gs,
            'selector_rank': rank,
            'selector_top_k': topk,
        },
    }

    def add_fq4(dct, prefix, N_out, K_in, std=0.08):
        mat = rng.normal(0.0, std, size=(N_out, K_in)).astype(np.float32)
        wp, ws, wo = ref_mg.quantize_fq4(mat, group_size=256)
        dct[prefix + '.weight_packed'] = wp
        dct[prefix + '.weight_scale'] = ws
        dct[prefix + '.weight_offset'] = wo

    def add_bf16(dct, name, shape, mean=0.0, std=0.2):
        dct[name] = ref_mg.to_bf16_round(rng.normal(mean, std, size=shape).astype(np.float32))

    tgt_w = {}
    add_fq4(tgt_w, 'model.language_model.embed_tokens', vocab, D, std=0.18)
    for il in range(nl_tgt):
        p = f'model.language_model.layers.{il}'
        add_bf16(tgt_w, f'{p}.input_layernorm.weight', (D,), 0.0, 0.2)
        add_bf16(tgt_w, f'{p}.post_attention_layernorm.weight', (D,), -0.2, 0.2)
        add_bf16(tgt_w, f'{p}.pre_feedforward_layernorm.weight', (D,), 0.1, 0.2)
        add_bf16(tgt_w, f'{p}.post_feedforward_layernorm.weight', (D,), -0.1, 0.2)
        add_fq4(tgt_w, f'{p}.self_attn.q_proj', nh * hd, D)
        add_fq4(tgt_w, f'{p}.self_attn.k_proj', nkv * hd, D)
        add_fq4(tgt_w, f'{p}.self_attn.v_proj', nkv * hd, D)
        add_fq4(tgt_w, f'{p}.self_attn.gate_proj', nh * hd, D)
        add_fq4(tgt_w, f'{p}.self_attn.o_proj', D, nh * hd)
        add_fq4(tgt_w, f'{p}.mlp.gate_proj', ffn, D)
        add_fq4(tgt_w, f'{p}.mlp.up_proj', ffn, D)
        add_fq4(tgt_w, f'{p}.mlp.down_proj', D, ffn)
    add_bf16(tgt_w, 'model.language_model.norm.weight', (D,), 0.5, 0.5)
    add_fq4(tgt_w, 'lm_head', vocab, D, std=0.08)

    asst_w = {}
    nt = len(tap_layers)
    CP = 2 * ks * (D // gs)
    add_fq4(asst_w, 'fc', D, nt * D, std=0.04)
    add_bf16(asst_w, 'hidden_norm.weight', (D,), 0.35, 0.05)
    add_bf16(asst_w, 'norm.weight', (D,), 0.50, 0.08)
    add_bf16(asst_w, 'candidate_selector.hidden_projection.weight', (rank, D), 0.0, 0.04)
    add_bf16(asst_w, 'candidate_selector.predecessor_codebook', (vocab, rank), 0.0, 0.25)
    add_bf16(asst_w, 'candidate_selector.successor_codebook', (vocab, rank), 0.0, 0.35)
    for il in range(nl_df):
        p = f'layers.{il}'
        add_bf16(asst_w, f'{p}.input_layernorm.weight', (D,), 0.3, 0.05)
        add_bf16(asst_w, f'{p}.post_attention_layernorm.weight', (D,), 0.3, 0.05)
        add_bf16(asst_w, f'{p}.self_attn.q_norm.weight', (hd,), 1.0, 0.25)
        add_bf16(asst_w, f'{p}.self_attn.k_norm.weight', (hd,), 1.0, 0.25)
        for conv_nm in ('attention_conv', 'mlp_conv'):
            bk = rng.normal(0.0, 0.04, size=(2, ks, D)).astype(np.float32)
            bk[:, 0, :] += 0.35
            asst_w[f'{p}.{conv_nm}.base_kernel'] = ref_mg.to_bf16_round(bk)
            add_bf16(asst_w, f'{p}.{conv_nm}.kernel_projection.weight', (CP, D), 0.0, 0.03)
        add_fq4(asst_w, f'{p}.self_attn.q_proj', nh * hd, D)
        add_fq4(asst_w, f'{p}.self_attn.k_proj', nkv * hd, D)
        add_fq4(asst_w, f'{p}.self_attn.v_proj', nkv * hd, D)
        add_fq4(asst_w, f'{p}.self_attn.o_proj', D, nh * hd)
        add_fq4(asst_w, f'{p}.mlp.gate_proj', ffn, D)
        add_fq4(asst_w, f'{p}.mlp.up_proj', ffn, D)
        add_fq4(asst_w, f'{p}.mlp.down_proj', D, ffn)

    return tgt_cfg, tgt_w, asst_cfg, asst_w


# ==================================================================================================== 1. Template & Wiring
class TestMuseGlimmerTemplateAndWiring(unittest.TestCase):
    def test_generation_extension_and_embedded_template(self):
        tok = MockMuseTokenizer()
        self.assertEqual(detect_parser_format(tok), 'muse_glimmer')
        b = TPL.PromptBuilder.from_tokenizer(tok)
        self.assertFalse(b.mark_literals)  # template neutralizes '<|' itself

        msgs = [
            {'role': 'system', 'content': 'System instructions with <|eot|> literal.'},
            {'role': 'user', 'content': 'Inspect foo.py'},
            {
                'role': 'assistant',
                'reasoning_content': 'Need to read foo.py',
                'content': 'Reading foo.py now.',
                'tool_calls': [
                    {'id': 'call_1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': {'path': 'foo.py', 'start_line': 1}}},
                    {'id': 'call_2', 'type': 'function', 'function': {'name': 'fs.list_dir', 'arguments': {'dir': '.', 'recursive': False}}},
                ],
            },
            {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'print("hi")\n'},
            {'role': 'tool', 'tool_call_id': 'call_2', 'content': 'foo.py\n'},
            {'role': 'user', 'content': 'Summarize.'},
        ]

        for eff, strength in (('low', 8), ('medium', 32), ('high', 256), ('xhigh', 512)):
            text = b.template.render(msgs, SAMPLE_TOOLS, add_generation_prompt=True, reasoning_effort=eff)
            self.assertTrue(text.startswith('<|begin_of_text|><|start|>system<|message|>'))
            self.assertIn(f'Reasoning strength: {strength}.', text)
            self.assertIn('< |eot|>', text)  # literal neutralized
            self.assertIn('<|start|>assistant to=self<|message|>Need to read foo.py<|eom|>', text)
            self.assertIn('<|start|>assistant to=commentary<|message|>Reading foo.py now.<|eom|>', text)
            self.assertIn('<|start|>read_file to=assistant<|message|>print("hi")\n<|eot|>', text)
            self.assertIn('<|start|>fs.list_dir to=assistant<|message|>foo.py\n<|eot|>', text)
            self.assertTrue(text.endswith('<|start|>assistant'))

        # Build tokens: single BOS (no double BOS) and root/user marks present
        saved_profiles = copy.deepcopy(TPL.MODEL_PROFILES)
        saved_default = TPL.DEFAULT_MODEL
        try:
            arch.ARCHS['muse_glimmer'].set_ids('muse-glimmer-30b', tok)
            self.assertIn('muse-glimmer-30b', TPL.MODEL_PROFILES)
            for lvl in ('low', 'medium', 'high', 'xhigh'):
                self.assertIn(f'muse-glimmer-30b-{lvl}', TPL.MODEL_PROFILES)
                self.assertEqual(TPL.MODEL_PROFILES[f'muse-glimmer-30b-{lvl}']['reasoning_effort'], lvl)
            self.assertEqual(TPL.MODEL_PROFILES['muse-glimmer-30b']['reasoning_effort'], 'xhigh')
            self.assertIn('muse-glimmer-30b-nothink', TPL.MODEL_PROFILES)

            p = b.build(msgs, SAMPLE_TOOLS, model='muse-glimmer-30b-medium', marks=True)
            self.assertEqual(p.ids[0], tok.bos_id)
            self.assertNotEqual(p.ids[1], tok.bos_id)
            self.assertEqual(p.text.count('<|begin_of_text|>'), 1)
            self.assertIn('root', p.marks)
            self.assertIn('user', p.marks)
            self.assertGreater(p.marks['user'], p.marks['root'])
        finally:
            TPL.MODEL_PROFILES.clear()
            TPL.MODEL_PROFILES.update(saved_profiles)
            TPL.DEFAULT_MODEL = saved_default

    def test_normalize_preserves_tool_call_id_and_namespace_tools(self):
        # OpenAI wire -> template form
        req = {
            'messages': [
                {'role': 'system', 'content': 'Be precise.'},
                {'role': 'user', 'content': 'Check files'},
                {
                    'role': 'assistant',
                    'content': 'Checking.',
                    'reasoning_content': 'Plan.',
                    'tool_calls': [{'id': 'c42', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{"path": "a.py"}'}}],
                },
                {'role': 'tool', 'tool_call_id': 'c42', 'name': 'read_file', 'content': 'ok'},
            ],
            'tools': SAMPLE_TOOLS,
        }
        norm = N.openai_chat_to_template(req)
        msgs, tools = norm['messages'], norm['tools']
        self.assertEqual(msgs[2]['tool_calls'][0]['function']['arguments'], {'path': 'a.py'})
        self.assertEqual(msgs[3]['tool_call_id'], 'c42')
        self.assertEqual(msgs[3]['name'], 'read_file')
        self.assertEqual(len(tools), 3)
        self.assertEqual(tools[2]['type'], 'namespace')

        # Anthropic wire -> template form
        areq = {
            'system': 'Be precise.',
            'messages': [
                {'role': 'user', 'content': 'Check files'},
                {
                    'role': 'assistant',
                    'content': [
                        {'type': 'thinking', 'thinking': 'Plan.'},
                        {'type': 'text', 'text': 'Checking.'},
                        {'type': 'tool_use', 'id': 'toolu_7', 'name': 'read_file', 'input': {'path': 'a.py'}},
                    ],
                },
                {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'toolu_7', 'content': 'ok'}]},
            ],
            'tools': [{'name': 'read_file', 'description': 'Read', 'input_schema': {'type': 'object', 'properties': {'path': {'type': 'string'}}}}],
        }
        amsgs = N.anthropic_to_template(areq)['messages']
        tool_msg = [m for m in amsgs if m['role'] == 'tool'][0]
        self.assertEqual(tool_msg['tool_call_id'], 'toolu_7')

    def test_generation_config_defaults_and_cli_recipe(self):
        td = tempfile.mkdtemp(prefix='mg-cfg-test-')
        try:
            tgt = os.path.join(td, 'Muse-Glimmer-Test')
            asst = os.path.join(td, 'Muse-Glimmer-Test-assistant')
            os.makedirs(tgt)
            os.makedirs(asst)
            with open(os.path.join(tgt, 'config.json'), 'w', encoding='utf-8') as f:
                json.dump({'model_type': 'muse_glimmer', 'text_config': {'model_type': 'muse_glimmer_text'}}, f)
            with open(os.path.join(tgt, 'generation_config.json'), 'w', encoding='utf-8') as f:
                json.dump({'do_sample': True, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 64,
                           'eos_token_id': [200001, 200008], 'bos_token_id': 200000}, f)
            with open(os.path.join(asst, 'config.json'), 'w', encoding='utf-8') as f:
                json.dump({'architectures': ['DFlash2DraftModel'], 'is_causal': False}, f)

            sp, sp_nothink, max_out = S.model_defaults(tgt, {})
            self.assertEqual((sp.temperature, sp.top_p, sp.top_k), (1.0, 0.95, 64))
            self.assertIsNone(sp_nothink)
            self.assertIsNone(max_out)
            self.assertEqual(arch.of(tgt).parser_format, 'muse_glimmer')

            # CLI eos_ids_of excludes <|eom|> and includes both EOS tokens
            tok = MockMuseTokenizer()
            self.assertEqual(serve_cli.eos_ids_of(tok), (tok.EOS_TEXT_ID, tok.EOT_ID))
            self.assertNotIn(tok.EOM_ID, serve_cli.eos_ids_of(tok))

            # CLI --dflash flag auto-enables --draft dflash and binds assistant dir
            opt = serve_cli.parse(['--model', tgt, '--dflash', asst])
            A = serve_cli.recipe(opt)
            self.assertEqual(A.name, 'muse_glimmer')
            self.assertEqual(os.path.abspath(opt['model']), os.path.abspath(tgt))
            self.assertEqual(opt['draft'], 'dflash')
            self.assertEqual(os.path.abspath(opt['drafter']), os.path.abspath(asst))

            # Auto-discovery of <model>-assistant when --draft dflash without explicit --dflash
            opt2 = serve_cli.parse(['--model', tgt, '--draft', 'dflash'])
            serve_cli.recipe(opt2)
            self.assertEqual(os.path.abspath(opt2['drafter']), os.path.abspath(asst))
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_real_checkpoint_template_and_tokenizer(self):
        model_dir = _real_model_dir()
        if not model_dir:
            self.skipTest('Muse-Glimmer checkpoint not present on disk (set CAMINUS_MUSE_GLIMMER_DIR)')

        from caminus.serve.tokenizer import HFTokenizer
        tok = HFTokenizer.from_dir(model_dir)
        self.assertEqual(detect_parser_format(tok), 'muse_glimmer')
        self.assertEqual(tok.bos_id, 200000)
        self.assertEqual(tok.eos_ids, (200001, 200008))
        self.assertEqual(serve_cli.eos_ids_of(tok), (200001, 200008))
        self.assertEqual(tok.special.get('<|eom|>'), 200007)
        self.assertEqual(tok.special.get('<|start|>'), 200022)
        self.assertEqual(tok.special.get('<|message|>'), 200023)

        # TokenText must emit <|start|>, <|message|>, <|eom|> verbatim while skipping EOS (200001, 200008)
        tt = TokenText(tok, eos_ids=serve_cli.eos_ids_of(tok))
        txt, keep = tt.feed([200022, 200023, 200007, 200008, 200001])
        self.assertIsNone(keep)
        emitted = txt + tt.finish()
        self.assertEqual(emitted, '<|start|><|message|><|eom|>')

        # Generation config defaults from disk
        sp, _, _ = S.model_defaults(model_dir, {})
        self.assertEqual((sp.temperature, sp.top_p, sp.top_k), (1.0, 0.95, 64))

        # PromptBuilder + real chat_template.jinja
        b = TPL.PromptBuilder.from_tokenizer(tok)
        self.assertFalse(b.mark_literals)

        deferred_tools = list(SAMPLE_TOOLS) + [{
            'type': 'function',
            'defer_loading': True,
            'function': {
                'name': 'slow_search',
                'description': 'Deferred search tool.',
                'parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}},
            },
        }]
        conv = [
            {'role': 'system', 'content': 'You are Muse-Glimmer.'},
            {'role': 'user', 'content': 'Inspect foo.py and list the directory.'},
            {
                'role': 'assistant',
                'reasoning_content': 'Call read_file and fs.list_dir in parallel.',
                'content': 'I will inspect foo.py and list the directory.',
                'tool_calls': [
                    {'id': 'c1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': {'path': 'foo.py', 'start_line': 1}}},
                    {'id': 'c2', 'type': 'function', 'function': {'name': 'fs.list_dir', 'arguments': {'dir': '.', 'recursive': False}}},
                ],
            },
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'def f(): return 1\n'},
            {'role': 'tool', 'tool_call_id': 'c2', 'content': 'foo.py\nbar.py\n'},
            {'role': 'user', 'content': 'Done?'},
        ]

        # Byte-for-byte parity vs HuggingFace transformers.apply_chat_template (when installed)
        try:
            os.environ.setdefault('HF_HUB_OFFLINE', '1')
            os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
            from transformers import AutoTokenizer
            hf_tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        except Exception:  # noqa: BLE001
            hf_tok = None

        for eff, strength in (('low', 8), ('medium', 32), ('high', 256), ('xhigh', 512)):
            rendered = b.template.render(copy.deepcopy(conv), copy.deepcopy(deferred_tools),
                                         add_generation_prompt=True, reasoning_effort=eff)
            self.assertIn(f'Reasoning strength: {strength}.', rendered)
            self.assertTrue(rendered.startswith('<|begin_of_text|>'))
            self.assertTrue(rendered.endswith('<|start|>assistant'))
            if hf_tok is not None:
                hf_rendered = hf_tok.apply_chat_template(
                    copy.deepcopy(conv), tools=copy.deepcopy(deferred_tools),
                    tokenize=False, add_generation_prompt=True, reasoning_effort=eff,
                )
                self.assertEqual(rendered, hf_rendered, f'template parity mismatch for effort={eff}')

        # Single BOS in PromptBuilder.build()
        saved_profiles = copy.deepcopy(TPL.MODEL_PROFILES)
        saved_default = TPL.DEFAULT_MODEL
        try:
            arch.ARCHS['muse_glimmer'].set_ids('muse-glimmer-30b', tok)
            p = b.build(conv, deferred_tools, model='muse-glimmer-30b-high')
            self.assertEqual(p.ids[0], 200000)
            self.assertNotEqual(p.ids[1], 200000)
        finally:
            TPL.MODEL_PROFILES.clear()
            TPL.MODEL_PROFILES.update(saved_profiles)
            TPL.DEFAULT_MODEL = saved_default


# ==================================================================================================== 2. Parser Tests
class TestMuseGlimmerParser(unittest.TestCase):
    def test_basic_reasoning_and_user(self):
        raw = ' to=self<|message|>Step 1: think.\nStep 2: verify.<|eom|><|start|>assistant to=user<|message|>Final answer!'
        p = make_output_parser('muse_glimmer', SAMPLE_TOOLS)
        evs = p.feed(raw) + p.finish()
        msg = p.message
        self.assertEqual(msg.reasoning_content, 'Step 1: think.\nStep 2: verify.')
        self.assertEqual(msg.content, 'Final answer!')
        self.assertEqual(msg.tool_calls, [])
        r, c, _, _ = _concat_events(evs, 0)
        self.assertEqual((r, c), (msg.reasoning_content, msg.content))
        _assert_no_leaks(self, msg.reasoning_content, 'basic reasoning')
        _assert_no_leaks(self, msg.content, 'basic content')

    def test_commentary_and_parallel_atem_tool_calls(self):
        raw = (
            ' to=self<|message|>Inspecting both files.<|eom|>'
            '<|start|>assistant to=commentary<|message|>Checking foo.py and directory listing.<|eom|>'
            '<|start|>assistant to=read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">  spaced path/foo.py  </atem:parameter>\n'
            '<atem:parameter name="start_line">42</atem:parameter>\n'
            '<atem:parameter name="raw">true</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls><|eom|>'
            '<|start|>assistant to=fs.list_dir<|message|><atem:function_calls>\n'
            '<atem:invoke name="fs.list_dir">\n'
            '<atem:parameter name="dir">./src</atem:parameter>\n'
            '<atem:parameter name="recursive">false</atem:parameter>\n'
            '<atem:parameter name="depth">3</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls>'
        )
        msg = parse_muse_text(raw, SAMPLE_TOOLS)
        self.assertEqual(msg.reasoning_content, 'Inspecting both files.')
        self.assertEqual(msg.content, 'Checking foo.py and directory listing.')
        self.assertEqual(len(msg.tool_calls), 2)
        self.assertEqual(msg.tool_calls[0].name, 'read_file')
        self.assertTrue(msg.tool_calls[0].complete)
        self.assertFalse(msg.tool_calls[0].cut)
        self.assertEqual(json.loads(msg.tool_calls[0].arguments), {
            'path': '  spaced path/foo.py  ',
            'start_line': 42,
            'raw': True,
        })
        self.assertEqual(msg.tool_calls[1].name, 'fs.list_dir')
        self.assertEqual(json.loads(msg.tool_calls[1].arguments), {
            'dir': './src',
            'recursive': False,
            'depth': 3,
        })

    def test_commentary_and_user_separation_and_multi_self(self):
        raw = (
            ' to=self<|message|>First thought.<|eom|>'
            '<|start|>assistant to=commentary<|message|>Working on it.<|eom|>'
            '<|start|>assistant to=self<|message|>Second thought.<|eom|>'
            '<|start|>assistant to=user<|message|>All done.'
        )
        # Verify identical under 1-char streaming and one-shot
        for step in (len(raw), 1, 3, 7):
            p = MuseGlimmerOutputParser(SAMPLE_TOOLS)
            evs = []
            for i in range(0, len(raw), step):
                evs += p.feed(raw[i:i + step])
            evs += p.finish()
            self.assertEqual(p.msg.reasoning_content, 'First thought.\n\nSecond thought.')
            self.assertEqual(p.msg.content, 'Working on it.\n\nAll done.')
            r, c, _, _ = _concat_events(evs, 0)
            self.assertEqual((r, c), (p.msg.reasoning_content, p.msg.content))

    def test_unstripped_string_whitespace_and_schema_coercion(self):
        raw = (
            ' to=edit_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="edit_file">\n'
            '<atem:parameter name="path">  /tmp/a b.py  </atem:parameter>\n'
            '<atem:parameter name="old_str">\n    def f():\n        return 1\n  </atem:parameter>\n'
            '<atem:parameter name="new_str">  42  </atem:parameter>\n'
            '<atem:parameter name="replace_all">true</atem:parameter>\n'
            '<atem:parameter name="tags">["a", "b", "c"]</atem:parameter>\n'
            '<atem:parameter name="meta">{"k": [1, 2], "ok": true, "n": null}</atem:parameter>\n'
            '<atem:parameter name="ratio">3.5</atem:parameter>\n'
            '<atem:parameter name="nullable">null</atem:parameter>\n'
            '<atem:parameter name="any_val">  keep spaces  </atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls>'
        )
        msg = parse_muse_text(raw, SAMPLE_TOOLS)
        self.assertEqual(len(msg.tool_calls), 1)
        args = json.loads(msg.tool_calls[0].arguments)
        self.assertEqual(args['path'], '  /tmp/a b.py  ')
        self.assertEqual(args['old_str'], '\n    def f():\n        return 1\n  ')
        # Even though "  42  " looks numeric if stripped, schema is string -> NEVER strip!
        self.assertEqual(args['new_str'], '  42  ')
        self.assertIs(args['replace_all'], True)
        self.assertEqual(args['tags'], ['a', 'b', 'c'])
        self.assertEqual(args['meta'], {'k': [1, 2], 'ok': True, 'n': None})
        self.assertEqual(args['ratio'], 3.5)
        self.assertIsNone(args['nullable'])
        # ALL_TYPES: whitespace-padded non-JSON stays exact string!
        self.assertEqual(args['any_val'], '  keep spaces  ')

        # Direct coerce_atem_value unit assertions
        self.assertEqual(coerce_atem_value('  hi  ', frozenset([T_STR])), ('"  hi  "', False))
        self.assertEqual(coerce_atem_value(' 42 ', frozenset([T_INT])), ('42', True))
        self.assertEqual(coerce_atem_value("{'x': True}", frozenset([T_OBJ])), ('{"x": true}', True))
        self.assertEqual(coerce_atem_value('123', ALL_TYPES), ('123', False))
        self.assertEqual(coerce_atem_value('{"a": 1}', ALL_TYPES), ('{"a": 1}', False))
        self.assertEqual(coerce_atem_value('[1, 2]', ALL_TYPES), ('[1, 2]', False))
        self.assertEqual(coerce_atem_value('true', ALL_TYPES), ('true', False))
        self.assertEqual(coerce_atem_value('null', ALL_TYPES), ('null', False))
        self.assertEqual(coerce_atem_value(' 123', ALL_TYPES), ('" 123"', False))

    def test_html_entities_in_attrs_only_not_bodies(self):
        raw = (
            ' to=fs.stat_path<|message|><atem:function_calls>\n'
            '<atem:invoke name="fs.stat_path">\n'
            '<atem:parameter name="a&amp;b">1 &lt; 2 &amp; &quot;hi&quot; &#39;ok&#39;</atem:parameter>\n'
            '<atem:parameter name="x&quot;y&#39;z">  &amp;verbatim&lt;&gt;  </atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls>'
        )
        msg = parse_muse_text(raw, SAMPLE_TOOLS)
        self.assertEqual(len(msg.tool_calls), 1)
        args = json.loads(msg.tool_calls[0].arguments)
        self.assertEqual(args['a&b'], '1 &lt; 2 &amp; &quot;hi&quot; &#39;ok&#39;')
        self.assertEqual(args['x"y\'z'], '  &amp;verbatim&lt;&gt;  ')

    def test_toolset_aliases_and_undeclared_tools(self):
        ts = ToolSet(SAMPLE_TOOLS)
        self.assertEqual(ts.resolve('fs.list_dir'), 'fs.list_dir')
        self.assertEqual(ts.resolve('fs__list_dir'), 'fs.list_dir')
        self.assertEqual(ts.resolve('fs_list_dir'), 'fs.list_dir')
        self.assertEqual(ts.resolve('list_dir'), 'fs.list_dir')
        self.assertEqual(ts.resolve('READ_FILE'), 'read_file')
        self.assertEqual(ts.resolve('mystery_tool'), 'mystery_tool')

        raw = (
            ' to=fs__list_dir<|message|><atem:function_calls>\n'
            '<atem:invoke name="fs__list_dir">\n'
            '<atem:parameter name="dir">.</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls><|eom|>'
            '<|start|>assistant to=unknown_tool<|message|><atem:function_calls>\n'
            '<atem:invoke name="unknown_tool">\n'
            '<atem:parameter name="k">v</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls>'
        )
        p = MuseGlimmerOutputParser(SAMPLE_TOOLS)
        p.feed(raw)
        p.finish()
        self.assertEqual([tc.name for tc in p.msg.tool_calls], ['fs.list_dir', 'unknown_tool'])
        self.assertTrue(any('fs__list_dir' in n and 'fs.list_dir' in n for n in p.notes), p.notes)
        self.assertTrue(any('undeclared' in n for n in p.notes), p.notes)

    def test_parallel_false_and_parse_tools_false(self):
        raw = (
            ' to=self<|message|>Run two.<|eom|>'
            '<|start|>assistant to=read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="read_file"><atem:parameter name="path">a.py</atem:parameter></atem:invoke>\n'
            '</atem:function_calls><|eom|>'
            '<|start|>assistant to=read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="read_file"><atem:parameter name="path">b.py</atem:parameter></atem:invoke>\n'
            '</atem:function_calls>'
        )
        p_single = MuseGlimmerOutputParser(SAMPLE_TOOLS, parallel=False)
        p_single.feed(raw)
        p_single.finish()
        self.assertEqual(len(p_single.msg.tool_calls), 1)
        self.assertEqual(json.loads(p_single.msg.tool_calls[0].arguments), {'path': 'a.py'})

        # parse_tools=False (tool_choice='none') emits zero tool calls and strips all control tags/headers
        # (raw body becomes content, matching OutputParser(parse_tools=False) semantics)
        p_none = MuseGlimmerOutputParser(SAMPLE_TOOLS, parse_tools=False)
        p_none.feed(raw)
        p_none.finish()
        self.assertEqual(p_none.msg.tool_calls, [])
        self.assertEqual(p_none.msg.reasoning_content, 'Run two.')
        for ctrl in (START_TAG, MSG_TAG, EOM_TAG, EOT_TAG, END_TEXT_TAG, 'to=read_file'):
            self.assertNotIn(ctrl, p_none.msg.content)

        # thinking=False routes to=self into content instead of reasoning_content
        p_nothink = MuseGlimmerOutputParser(SAMPLE_TOOLS, thinking=False)
        p_nothink.feed(' to=self<|message|>No think channel.<|eom|><|start|>assistant to=user<|message|>Answer.')
        p_nothink.finish()
        self.assertEqual(p_nothink.msg.reasoning_content, '')
        self.assertEqual(p_nothink.msg.content, 'No think channel.\n\nAnswer.')

    def test_truncation_cut_calls_and_malformed_recovery(self):
        # 1. Cut mid-parameter at EOF -> cut=True, complete=False, partial value dropped, valid JSON
        cut_raw = (
            ' to=read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">foo.py</atem:parameter>\n'
            '<atem:parameter name="start_line">12'
        )
        p = MuseGlimmerOutputParser(SAMPLE_TOOLS)
        p.feed(cut_raw)
        p.finish()
        self.assertEqual(len(p.msg.tool_calls), 1)
        tc = p.msg.tool_calls[0]
        self.assertTrue(tc.cut)
        self.assertFalse(tc.complete)
        self.assertEqual(json.loads(tc.arguments), {'path': 'foo.py'})
        self.assertEqual(p.msg.usable_calls(), [])  # cut call excluded from non-streaming usable_calls

        # 2. Missing closing </atem:invoke></atem:function_calls> after completed parameter -> complete=False, cut=False
        noclose = (
            ' to=read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">foo.py</atem:parameter>\n'
        )
        msg2 = parse_muse_text(noclose, SAMPLE_TOOLS)
        self.assertEqual(len(msg2.tool_calls), 1)
        self.assertFalse(msg2.tool_calls[0].complete)
        self.assertFalse(msg2.tool_calls[0].cut)
        self.assertEqual(json.loads(msg2.tool_calls[0].arguments), {'path': 'foo.py'})

        # 3. Abrupt <|eom|> mid-parameter -> cut=True, zero <|eom|> leak, subsequent user message parsed cleanly!
        abrupt = (
            ' to=read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">half<|eom|>'
            '<|start|>assistant to=user<|message|>Recovered.'
        )
        msg3 = parse_muse_text(abrupt, SAMPLE_TOOLS)
        self.assertEqual(len(msg3.tool_calls), 1)
        self.assertTrue(msg3.tool_calls[0].cut)
        self.assertEqual(json.loads(msg3.tool_calls[0].arguments), {'path': 'half'})
        self.assertEqual(msg3.content, 'Recovered.')

        # 4. Missing <atem:function_calls> wrapper and missing invoke name (falls back to channel recipient)
        nowrap = ' to=read_file<|message|><atem:invoke><atem:parameter name="path">x.py</atem:parameter></atem:invoke>'
        msg4 = parse_muse_text(nowrap, SAMPLE_TOOLS)
        self.assertEqual(len(msg4.tool_calls), 1)
        self.assertEqual(msg4.tool_calls[0].name, 'read_file')
        self.assertEqual(json.loads(msg4.tool_calls[0].arguments), {'path': 'x.py'})

        # 5. Literal </atem:parameter> inside string parameter body followed by real next parameter
        lit = (
            ' to=edit_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="edit_file">\n'
            '<atem:parameter name="path">a.py</atem:parameter>\n'
            '<atem:parameter name="old_str">s = "</atem:parameter> still inside"</atem:parameter>\n'
            '<atem:parameter name="new_str">ok</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls>'
        )
        for step in (len(lit), 1, 5):
            p5 = MuseGlimmerOutputParser(SAMPLE_TOOLS)
            for i in range(0, len(lit), step):
                p5.feed(lit[i:i + step])
            p5.finish()
            self.assertEqual(json.loads(p5.msg.tool_calls[0].arguments), {
                'path': 'a.py',
                'old_str': 's = "</atem:parameter> still inside"',
                'new_str': 'ok',
            })

        # 6. Plain-text fallback (no header) AND truncated partial headers -> zero leak!
        msg_plain = parse_muse_text('Plain fallback without header.', SAMPLE_TOOLS)
        self.assertEqual(msg_plain.content, 'Plain fallback without header.')

        for partial in (' to=se', ' to=self<|mess', '<|start|>assist', ' to=user<|message|>Hi<|eo',
                        ' to=self<|message|>Think<|eom|><|start|>assistant to=us'):
            p6 = MuseGlimmerOutputParser(SAMPLE_TOOLS)
            for ch in partial:
                p6.feed(ch)
            p6.finish()
            _assert_no_leaks(self, p6.msg.reasoning_content, partial)
            _assert_no_leaks(self, p6.msg.content, partial)

    def test_randomized_streaming_equivalence_120_cases(self):
        """120 randomized Muse-Glimmer turns: 1-char, random chunks, tag-split chunks == one-shot,
        plus OpenAI and Anthropic delta/message round-trips and zero control/ATEM tag leaks."""
        rng = random.Random(517)
        words = ['alpha', 'beta', '  padded  ', 'line1\nline2', 'x < y & "z"', 'path/to/file.py',
                 'def f(x):\n    return x + 1', 'JSON [1, 2]', 'emoji \u2713', '<tag>not_atem</tag>']

        def synth_turn(idx):
            parts = []
            if idx % 3 != 0:
                parts.append(f' to=self<|message|>{rng.choice(words)} thought #{idx}.<|eom|>')
                head_prefix = '<|start|>assistant'
            else:
                head_prefix = ''
            if idx % 4 in (1, 2):
                parts.append(f'{head_prefix} to=commentary<|message|>Update {idx}: {rng.choice(words)}<|eom|>')
                head_prefix = '<|start|>assistant'
            n_tools = idx % 3
            for t in range(n_tools):
                if t % 2 == 0:
                    p_str = rng.choice(['  a.py  ', 'dir/b.py', '\n  indent.py\n'])
                    n_int = rng.randint(1, 500)
                    b_val = rng.choice(['true', 'false'])
                    body = (
                        '<atem:function_calls>\n'
                        '<atem:invoke name="read_file">\n'
                        f'<atem:parameter name="path">{p_str}</atem:parameter>\n'
                        f'<atem:parameter name="start_line">{n_int}</atem:parameter>\n'
                        f'<atem:parameter name="raw">{b_val}</atem:parameter>\n'
                        '</atem:invoke>\n'
                        '</atem:function_calls>'
                    )
                    recip = 'read_file'
                else:
                    old_s = rng.choice(words)
                    new_s = rng.choice(words)
                    tags_j = json.dumps([rng.choice(['x', 'y']), str(idx)])
                    meta_j = json.dumps({'id': idx, 'ok': idx % 2 == 0})
                    body = (
                        '<atem:function_calls>\n'
                        '<atem:invoke name="edit_file">\n'
                        f'<atem:parameter name="path">f_{idx}.py</atem:parameter>\n'
                        f'<atem:parameter name="old_str">{old_s}</atem:parameter>\n'
                        f'<atem:parameter name="new_str">{new_s}</atem:parameter>\n'
                        f'<atem:parameter name="tags">{tags_j}</atem:parameter>\n'
                        f'<atem:parameter name="meta">{meta_j}</atem:parameter>\n'
                        '</atem:invoke>\n'
                        '</atem:function_calls>'
                    )
                    recip = 'edit_file'
                tail = '<|eom|>' if (t + 1 < n_tools or idx % 5 == 0) else ''
                parts.append(f'{head_prefix} to={recip}<|message|>{body}{tail}')
                head_prefix = '<|start|>assistant'
            if n_tools == 0 or idx % 5 == 0:
                parts.append(f'{head_prefix} to=user<|message|>Answer {idx}: {rng.choice(words)}')
            text = ''.join(parts)
            # Also test random truncation on 20% of cases
            if idx % 5 == 4 and len(text) > 10:
                text = text[:rng.randint(5, len(text) - 1)]
            return text

        for idx in range(120):
            raw = synth_turn(idx)
            # One-shot reference
            ref_p = MuseGlimmerOutputParser(SAMPLE_TOOLS)
            ref_evs = ref_p.feed(raw) + ref_p.finish()
            ref_msg = ref_p.result()
            _assert_no_leaks(self, ref_msg.reasoning_content, f'case {idx} ref reasoning')
            _assert_no_leaks(self, ref_msg.content, f'case {idx} ref content')
            for tc in ref_msg.tool_calls:
                json.loads(tc.arguments)  # every tool_call arguments MUST be valid JSON

            # Test 3 streaming chunkings: 1-char, random 1..9 chars, and mid-tag splits
            chunkings = [[ch for ch in raw]]
            for _ in range(2):
                chks, pos = [], 0
                while pos < len(raw):
                    step = rng.randint(1, 9)
                    chks.append(raw[pos:pos + step])
                    pos += step
                chunkings.append(chks)

            for ci, chunks in enumerate(chunkings):
                p = MuseGlimmerOutputParser(SAMPLE_TOOLS)
                evs = []
                for ch in chunks:
                    evs += p.feed(ch)
                evs += p.finish()
                msg = p.result()
                self.assertEqual(msg.reasoning_content, ref_msg.reasoning_content, (idx, ci))
                self.assertEqual(msg.content, ref_msg.content, (idx, ci))
                self.assertEqual([(t.name, t.arguments, t.complete, t.cut) for t in msg.tool_calls],
                                 [(t.name, t.arguments, t.complete, t.cut) for t in ref_msg.tool_calls], (idx, ci))

                r, c, tc_stream, _ = _concat_events(evs, len(msg.tool_calls))
                self.assertEqual(r, msg.reasoning_content, (idx, ci))
                self.assertEqual(c, msg.content, (idx, ci))
                self.assertEqual(tc_stream, [(t.name, t.arguments) for t in msg.tool_calls], (idx, ci))

                # OpenAI delta accumulation round-trip
                oai_s = D.OpenAIStream(id_fn=lambda k=iter(range(100)): f'call_{next(k)}')
                oai_acc = D.apply_openai_deltas(oai_s.deltas(evs))
                self.assertEqual(oai_acc['reasoning_content'], msg.reasoning_content)
                self.assertEqual(oai_acc['content'], msg.content)
                self.assertEqual([(x['name'], x['arguments']) for x in oai_acc['tool_calls']],
                                 [(t.name, t.arguments) for t in msg.tool_calls])
                oai_m = D.openai_message(msg, ids=oai_s.ids)
                self.assertEqual(oai_m.get('reasoning_content', ''), msg.reasoning_content)

                # Anthropic stream block round-trip
                anth_s = D.AnthropicStream(id_fn=lambda k=iter(range(100)): f'toolu_{next(k)}')
                a_evs = anth_s.events(evs) + anth_s.close()
                a_think = ''.join(e['delta']['thinking'] for e in a_evs
                                  if e['type'] == 'content_block_delta' and e['delta']['type'] == 'thinking_delta')
                a_text = ''.join(e['delta']['text'] for e in a_evs
                                 if e['type'] == 'content_block_delta' and e['delta']['type'] == 'text_delta')
                self.assertEqual(a_think, msg.reasoning_content)
                self.assertEqual(a_text, msg.content)
                # Every started block is closed
                starts = [e['index'] for e in a_evs if e['type'] == 'content_block_start']
                stops = [e['index'] for e in a_evs if e['type'] == 'content_block_stop']
                self.assertEqual(starts, stops)
                # Non-streaming Anthropic content blocks
                D.anthropic_content(msg, ids=anth_s.ids)

    def test_agentmon_atem_classification_and_tool_report(self):
        cc = agentmon.ContentClass()
        cc.feed(' to=read_file<|message|><atem:function_calls>\n<atem:invoke name="read_file">')
        self.assertEqual(cc.cls, 'tool')
        cc.feed('</atem:invoke></atem:function_calls>')
        self.assertEqual(cc.cls, 'prose')
        cc.feed('<atem:function_calls><atem:invoke name="bash">')
        self.assertEqual(cc.cls, 'shell')
        cc.feed('</atem:invoke></atem:function_calls>')
        self.assertEqual(cc.cls, 'prose')

        p = MuseGlimmerOutputParser(SAMPLE_TOOLS)
        p.feed(' to=read_file<|message|><atem:function_calls><atem:invoke name="read_file">'
               '<atem:parameter name="path">x.py')
        p.finish()
        ok, fails, _ = agentmon.tool_call_report(p.msg, p.notes)
        self.assertEqual(ok, 0)
        self.assertEqual(fails['cut'], 1)

        # Also test parse_text(..., fmt='muse_glimmer')
        m = parse_text(' to=user<|message|>Hello!', SAMPLE_TOOLS, fmt='muse_glimmer')
        self.assertEqual(m.content, 'Hello!')


# ==================================================================================================== 3. Mock HTTP E2E
class TestMuseGlimmerMockHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved_profiles = copy.deepcopy(TPL.MODEL_PROFILES)
        cls._saved_default = TPL.DEFAULT_MODEL
        cls.tok = MockMuseTokenizer()
        arch.ARCHS['muse_glimmer'].set_ids('muse-glimmer-30b', cls.tok)
        cls.eng = ScriptedEngine(ntok=4)
        cls.sess = MockSession(cls.eng, max_ctx=8192, eos_ids=cls.tok.eos_ids)
        cls.log_dir = tempfile.mkdtemp(prefix='mg-http-test-')
        cls.builder = TPL.PromptBuilder.from_tokenizer(cls.tok)
        cls.srv = K3Server(
            cls.sess, cls.tok, port=0, log_dir=cls.log_dir, builder=cls.builder,
            model_alias='muse-glimmer-30b', proc_name=None,
            sampling=S.SamplingParams(temperature=1.0, top_p=0.95, top_k=64),
            parser_format='muse_glimmer',
        ).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()
        shutil.rmtree(cls.log_dir, ignore_errors=True)
        TPL.MODEL_PROFILES.clear()
        TPL.MODEL_PROFILES.update(cls._saved_profiles)
        TPL.DEFAULT_MODEL = cls._saved_default

    def _register(self, wire_req, raw_reply_with_eot, api='openai'):
        norm = N.openai_chat_to_template(wire_req) if api == 'openai' else N.anthropic_to_template(wire_req)
        p = self.builder.build(norm['messages'], norm['tools'], model=norm['model'], client_kwargs=norm['client_kwargs'])
        r_ids = self.tok.encode(raw_reply_with_eot, parse_special=True)
        self.eng.register(p.ids, r_ids)
        return p.ids, r_ids

    def test_openai_sync_and_sse_multiturn(self):
        turn1_raw = (
            ' to=self<|message|>I should read foo.py and stat path.<|eom|>'
            '<|start|>assistant to=commentary<|message|>Checking files.<|eom|>'
            '<|start|>assistant to=read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">  foo.py  </atem:parameter>\n'
            '<atem:parameter name="start_line">7</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls><|eom|>'
            '<|start|>assistant to=fs.stat_path<|message|><atem:function_calls>\n'
            '<atem:invoke name="fs.stat_path">\n'
            '<atem:parameter name="a&amp;b">1 &lt; 2</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls><|eot|>'
        )
        turn2_raw = (
            ' to=self<|message|>Everything looks good.<|eom|>'
            '<|start|>assistant to=user<|message|>All checks passed!<|eot|>'
        )

        for stream in (False, True):
            tag = 'sse' if stream else 'sync'
            req1 = {
                'model': 'muse-glimmer-30b',
                'messages': [
                    {'role': 'system', 'content': f'Test {tag}'},
                    {'role': 'user', 'content': f'Inspect ({tag})'},
                ],
                'tools': SAMPLE_TOOLS,
                'temperature': 0.0,
                'stream': stream,
                'stream_options': {'include_usage': True},
            }
            p1_ids, r1_ids = self._register(req1, turn1_raw, api='openai')

            if not stream:
                st, _, body = _http_request(self.srv, 'POST', '/v1/chat/completions', req1)
                self.assertEqual(st, 200, body)
                j = json.loads(body)
                ch = j['choices'][0]
                msg1 = ch['message']
                fin1 = ch['finish_reason']
            else:
                st, _, body = _http_request(self.srv, 'POST', '/v1/chat/completions', req1)
                self.assertEqual(st, 200, body)
                evs = _parse_sse(body)
                chunks = [json.loads(d) for _, d in evs if d != '[DONE]']
                acc = D.apply_openai_deltas([c['choices'][0]['delta'] for c in chunks if c.get('choices')])
                fin1 = [c['choices'][0]['finish_reason'] for c in chunks if c.get('choices') and c['choices'][0]['finish_reason']][0]
                msg1 = {
                    'role': 'assistant',
                    'reasoning_content': acc['reasoning_content'],
                    'content': acc['content'],
                    'tool_calls': [{'id': c['id'], 'type': 'function',
                                    'function': {'name': c['name'], 'arguments': c['arguments']}}
                                   for c in acc['tool_calls']],
                }

            self.assertEqual(fin1, 'tool_calls')
            self.assertEqual(msg1['reasoning_content'], 'I should read foo.py and stat path.')
            self.assertEqual(msg1['content'], 'Checking files.')
            _assert_no_leaks(self, msg1['reasoning_content'], f'oai {tag} r1')
            _assert_no_leaks(self, msg1['content'] or '', f'oai {tag} c1')
            self.assertEqual(len(msg1['tool_calls']), 2)
            self.assertEqual(msg1['tool_calls'][0]['function']['name'], 'read_file')
            self.assertEqual(json.loads(msg1['tool_calls'][0]['function']['arguments']),
                             {'path': '  foo.py  ', 'start_line': 7})
            self.assertEqual(msg1['tool_calls'][1]['function']['name'], 'fs.stat_path')
            self.assertEqual(json.loads(msg1['tool_calls'][1]['function']['arguments']),
                             {'a&b': '1 &lt; 2'})

            # Turn 2: feed tool results back and verify prefix reuse + final answer
            req2 = {
                'model': 'muse-glimmer-30b',
                'messages': req1['messages'] + [
                    msg1,
                    {'role': 'tool', 'tool_call_id': msg1['tool_calls'][0]['id'], 'content': 'ok1'},
                    {'role': 'tool', 'tool_call_id': msg1['tool_calls'][1]['id'], 'content': 'ok2'},
                ],
                'tools': SAMPLE_TOOLS,
                'temperature': 0.0,
                'stream': stream,
                'stream_options': {'include_usage': True},
            }
            self._register(req2, turn2_raw, api='openai')
            st2, _, body2 = _http_request(self.srv, 'POST', '/v1/chat/completions', req2)
            self.assertEqual(st2, 200, body2)
            if not stream:
                j2 = json.loads(body2)
                msg2 = j2['choices'][0]['message']
                fin2 = j2['choices'][0]['finish_reason']
                cached2 = j2['usage']['prompt_tokens_details']['cached_tokens']
            else:
                evs2 = _parse_sse(body2)
                chunks2 = [json.loads(d) for _, d in evs2 if d != '[DONE]']
                acc2 = D.apply_openai_deltas([c['choices'][0]['delta'] for c in chunks2 if c.get('choices')])
                msg2 = {'reasoning_content': acc2['reasoning_content'], 'content': acc2['content']}
                fin2 = [c['choices'][0]['finish_reason'] for c in chunks2 if c.get('choices') and c['choices'][0]['finish_reason']][0]
                cached2 = [c['usage']['prompt_tokens_details']['cached_tokens'] for c in chunks2 if c.get('usage')][-1]
            self.assertEqual(fin2, 'stop')
            self.assertEqual(msg2['reasoning_content'], 'Everything looks good.')
            self.assertEqual(msg2['content'], 'All checks passed!')
            _assert_no_leaks(self, msg2['reasoning_content'], f'oai {tag} r2')
            _assert_no_leaks(self, msg2['content'], f'oai {tag} c2')
            self.assertGreaterEqual(cached2, len(p1_ids))

    def test_anthropic_sync_and_sse(self):
        anth_tools = [{
            'name': 'read_file',
            'description': 'Read a file.',
            'input_schema': SAMPLE_TOOLS[0]['function']['parameters'],
        }]
        turn1_raw = (
            ' to=self<|message|>Think before tool.<|eom|>'
            '<|start|>assistant to=commentary<|message|>Opening file.<|eom|>'
            '<|start|>assistant to=read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">main.py</atem:parameter>\n'
            '<atem:parameter name="start_line">10</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls><|eot|>'
        )

        for stream in (False, True):
            tag = 'anth-sse' if stream else 'anth-sync'
            req = {
                'model': 'muse-glimmer-30b',
                'max_tokens': 512,
                'system': f'Anthropic {tag}',
                'messages': [{'role': 'user', 'content': f'Read main.py ({tag})'}],
                'tools': anth_tools,
                'thinking': {'type': 'enabled', 'budget_tokens': 256},
                'temperature': 0.0,
                'stream': stream,
            }
            self._register(req, turn1_raw, api='anthropic')
            st, _, body = _http_request(self.srv, 'POST', '/v1/messages', req)
            self.assertEqual(st, 200, body)
            if not stream:
                j = json.loads(body)
                self.assertEqual(j['stop_reason'], 'tool_use')
                blocks = j['content']
                thinking = ''.join(b['thinking'] for b in blocks if b['type'] == 'thinking')
                text = ''.join(b['text'] for b in blocks if b['type'] == 'text')
                tools_out = [(b['name'], b['input']) for b in blocks if b['type'] == 'tool_use']
            else:
                evs = _parse_sse(body)
                objs = [json.loads(d) for _, d in evs]
                stop_r = [o['delta']['stop_reason'] for o in objs if o.get('type') == 'message_delta'][0]
                self.assertEqual(stop_r, 'tool_use')
                thinking = ''.join(o['delta']['thinking'] for o in objs
                                   if o.get('type') == 'content_block_delta' and o['delta']['type'] == 'thinking_delta')
                text = ''.join(o['delta']['text'] for o in objs
                               if o.get('type') == 'content_block_delta' and o['delta']['type'] == 'text_delta')
                tool_blocks = {}
                for o in objs:
                    if o.get('type') == 'content_block_start' and o['content_block']['type'] == 'tool_use':
                        tool_blocks[o['index']] = [o['content_block']['name'], '']
                    elif o.get('type') == 'content_block_delta' and o['delta']['type'] == 'input_json_delta':
                        tool_blocks[o['index']][1] += o['delta']['partial_json']
                tools_out = [(nm, json.loads(js)) for nm, js in tool_blocks.values()]

            self.assertEqual(thinking, 'Think before tool.')
            self.assertEqual(text, 'Opening file.')
            self.assertEqual(tools_out, [('read_file', {'path': 'main.py', 'start_line': 10})])
            _assert_no_leaks(self, thinking, tag)
            _assert_no_leaks(self, text, tag)

    def test_openai_tool_choice_named_forcing(self):
        """tool_choice naming a specific function forces ATEM invocation cleanly (thinking on & off)."""
        # Thinking on: model emits reasoning + <|eom|>, server forces <|start|>assistant to=read_file...
        req = {
            'model': 'muse-glimmer-30b',
            'messages': [{'role': 'user', 'content': 'Force read_file (thinking)'}],
            'tools': SAMPLE_TOOLS,
            'tool_choice': {'type': 'function', 'function': {'name': 'read_file'}},
            'temperature': 0.0,
            'stream': False,
        }
        full_reply = (
            ' to=self<|message|>Forced call.<|eom|>'
            '<|start|>assistant to=read_file<|message|><atem:function_calls>\n'
            '<atem:invoke name="read_file">\n'
            '<atem:parameter name="path">forced.py</atem:parameter>\n'
            '</atem:invoke>\n'
            '</atem:function_calls><|eot|>'
        )
        self._register(req, full_reply, api='openai')
        st, _, body = _http_request(self.srv, 'POST', '/v1/chat/completions', req)
        self.assertEqual(st, 200, body)
        j = json.loads(body)
        ch = j['choices'][0]
        self.assertEqual(ch['finish_reason'], 'tool_calls')
        self.assertEqual(ch['message']['reasoning_content'], 'Forced call.')
        self.assertEqual(len(ch['message']['tool_calls']), 1)
        self.assertEqual(ch['message']['tool_calls'][0]['function']['name'], 'read_file')
        self.assertEqual(json.loads(ch['message']['tool_calls'][0]['function']['arguments']), {'path': 'forced.py'})


# ==================================================================================================== 4. Non-greedy DFlash-2 Sampling
class TestMuseGlimmerDFlashSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tgt_cfg, cls.tgt_w, cls.asst_cfg, cls.asst_w = _make_tiny_mg_pair(seed=517)

    def _fresh_pair(self):
        tgt = ref_mg.MuseGlimmerRef(self.tgt_cfg, self.tgt_w)
        asst = ref_df.MuseGlimmerDFlashRef.from_target_ref(self.asst_cfg, self.asst_w, tgt)
        return tgt, asst

    def test_dflash_nongreedy_sampling_token_for_token_exact(self):
        """MuseGlimmerDFlashSession with temperature=1.0, top_p=0.95, top_k=64 matches generate_plain
        token-for-token across multiple seeds, stop-ID handling, and block sizes (k=3, k=7)."""
        prompt = [1, 10, 25, 42, 7, 19, 33]
        max_new = 18
        for seed, stops in ((7, ()), (42, (2, 3)), (1337, (2, 3))):
            prm = S.SamplingParams(temperature=1.0, top_p=0.95, top_k=64, seed=seed)
            tgt_ref, _ = self._fresh_pair()
            plain_out, _ = generate_plain(
                tgt_ref, prompt, max_new_tokens=max_new,
                stop_ids=stops, sampler=S.Sampler(prm),
            )
            if not stops:
                self.assertEqual(len(plain_out), max_new)
            else:
                self.assertTrue(1 <= len(plain_out) <= max_new)

            for k_draft in (3, 7):
                tgt_s, asst_s = self._fresh_pair()
                sess = MuseGlimmerDFlashSession(tgt_s, asst_s, k=k_draft, sampler=S.Sampler(prm))
                out, stats = sess.generate(
                    prompt, max_new_tokens=max_new,
                    stop_ids=stops,
                )
                self.assertEqual(out, plain_out, f'mismatch seed={seed} k={k_draft}')
                if len(plain_out) > 1:
                    self.assertGreater(stats['rounds'], 0)
                self.assertEqual(stats['emitted'] + 1, len(plain_out))

    def test_candsample_batched_parity_muse_glimmer_defaults(self):
        """candsample.emulate_rows + sample_and_match_batched == full-row Sampler(T=1.0, top_p=0.95, top_k=64)."""
        rng = np.random.default_rng(517)
        V, vh = 2048, 1024
        prm = S.SamplingParams(temperature=1.0, top_p=0.95, top_k=64, seed=99).resolve()
        hist = [int(x) for x in rng.integers(0, V, 32)]
        for it in range(50):
            full = (rng.standard_normal((16, V)) * 3.0).astype(np.float32)
            # Plant some accepted drafts matching row 0..1 so acceptance path is thoroughly exercised
            smp_ref = S.Sampler(prm)
            drafts = [int(rng.integers(0, V)) for _ in range(15)]
            if it % 2 == 0:
                p_ref = S.Sampler(prm)
                drafts[0] = p_ref.sample(full[0], hist)
                drafts[1] = p_ref.sample(full[1], hist + [drafts[0]])
            ref_toks = smp_ref.sample_and_match(full, drafts, hist)

            rows = CS.emulate_rows(full, vh, prm, hist, drafts, tie_order='high')
            V0 = np.stack([r.cards[0][0] for r in rows])
            I0 = np.stack([r.cards[0][1] for r in rows])
            V1 = np.stack([r.cards[1][0] for r in rows])
            I1 = np.stack([r.cards[1][1] for r in rows])
            smp_cand = S.Sampler(prm)
            got_toks = CS.sample_and_match_batched(V0, I0, V1, I1, smp_cand, drafts, hist, fetch=lambda j: full[j])
            self.assertEqual(got_toks, ref_toks, f'iter={it}')

    def test_drafter_inject_accepts_both_tap_layouts(self):
        """MuseGlimmerDFlashDrafter.inject() accepts [n_target_layers, n, D] AND native tap_buf [n, n_target_layers, D]."""
        import torch
        tgt1, asst1 = self._fresh_pair()
        tgt2, asst2 = self._fresh_pair()
        dr1 = MuseGlimmerDFlashDrafter(asst1, k=3)
        dr2 = MuseGlimmerDFlashDrafter(asst2, k=3)

        prompt = [1, 10, 25, 42, 7]
        logits1, taps1 = tgt1.forward(prompt, tap_layers=asst1.layers_tgt, return_taps=True)
        logits2, taps2 = tgt2.forward(prompt, tap_layers=asst2.layers_tgt, return_taps=True)
        self.assertTrue(np.allclose(logits1, logits2))

        # taps1 is [n, n_target_layers, D] (tap_buf layout); transpose to [n_target_layers, n, D]
        taps_nld = taps1.copy()
        taps_lnd = taps1.transpose(1, 0, 2).copy()

        dr1.inject(0, torch.from_numpy(taps_lnd))
        dr2.inject(0, torch.from_numpy(taps_nld))
        last_tok = int(np.argmax(logits1[-1]))
        d1 = dr1.draft(len(prompt), last_tok)
        d2 = dr2.draft(len(prompt), last_tok)
        self.assertEqual(d1, d2)

    def test_serve_session_contract_and_run_generation(self):
        """MuseGlimmerServeSession conforms to EngineSession contract and runs serve.generate.run_generation
        with both greedy and non-greedy (T=1.0, top_p=0.95, top_k=64) sampling + multi-turn prefix reuse."""
        tgt, asst = self._fresh_pair()
        dr = MuseGlimmerDFlashDrafter(asst, k=3)
        sess = MuseGlimmerServeSession(tgt, drafter=dr, eos_ids=(2, 3))
        self.assertEqual(contract_problems(sess), [])

        tok = MockMuseTokenizer()
        prompt = [1, 10, 25, 42, 7, 19]
        prm = S.SamplingParams(temperature=1.0, top_p=0.95, top_k=64, seed=2026)

        # Reference plain generation
        tgt_ref, _ = self._fresh_pair()
        ref_ids, _ = generate_plain(tgt_ref, prompt, max_new_tokens=14, stop_ids=(2, 3), sampler=S.Sampler(prm))

        # Run via serve.generate.run_generation (exact server decode loop)
        seen = []
        res = run_generation(sess, prompt, S.Sampler(prm), max_new=14, on_tokens=lambda ids: seen.extend(ids) or None, drafter=dr)
        self.assertEqual(res.gen_ids, ref_ids)
        self.assertEqual(seen, ref_ids)
        self.assertEqual(res.cached_n, 0)

        # Multi-turn follow-up reusing prefix: extend prompt + res.gen_ids + 2 new tokens
        prompt2 = prompt + res.gen_ids + [11, 22]
        tgt_ref2, _ = self._fresh_pair()
        ref_ids2, _ = generate_plain(tgt_ref2, prompt2, max_new_tokens=8, stop_ids=(2, 3),
                                     sampler=S.Sampler(S.SamplingParams(temperature=0.0)))
        res2 = run_generation(sess, prompt2, S.Sampler(S.SamplingParams(temperature=0.0)), max_new=8,
                              on_tokens=lambda ids: None, drafter=dr)
        self.assertEqual(res2.gen_ids, ref_ids2)
        self.assertGreater(res2.cached_n, len(prompt))


if __name__ == '__main__':
    unittest.main()
