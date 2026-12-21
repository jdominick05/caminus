"""Tokenizer and streaming detokenizer for the K3 server, built from the GGUF's own vocab and merges.

Encoding follows llama.cpp (llama-vocab.cpp) so that ids match `llama-tokenize` and llama-server:
  * special-token partition first: USER_DEFINED tokens (<think>, <tool_call>, ...) are always split out, CONTROL
    tokens (<|im_start|>, <|im_end|>, ...) only when parse_special is true (tokenizer_st_partition); UNUSED tokens
    ([PAD248077] ...) never are;
  * each text fragment is BPE-encoded with the GGUF's pre-tokenizer regex (qwen35, or qwen2 for Qwen3-Coder-Next) and
    GPT-2 byte-level mapping;
  * no Unicode normalization (llama.cpp's BPE path has none; HF's tokenizer.json applies NFC: the two differ only
    on non-NFC input, see `nfc`).
The BPE runs in HF `tokenizers` (Rust, releases the GIL); the special-token split is a Python regex.

Literal spans: the chat template output is passed with literal-tag marks (template.py: MARK/ESC). encode_prompt()
splits only at real special-token text, then un-marks each fragment and encodes it as plain text, so a literal
"<tool_call>" or "<|im_end|>" inside a tool result or user text becomes ordinary BPE tokens, never a special id."""
import codecs
import collections
import json
import os
import re
import threading
from array import array


from .vocab import BYTE, CONTROL, NORMAL, UNUSED, USER_DEFINED, Vocab, load_gguf_vocab

# llama.cpp's qwen35 pre-tokenizer (llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35); the tokenizer.json original has
# (?i:'s|'t|'re|'ve|'m|'ll|'d) for the first group, which is the same set.
QWEN35_PRE = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
              r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
# llama.cpp's qwen2 pre-tokenizer (LLAMA_VOCAB_PRE_TYPE_QWEN2: Qwen3-Coder-Next / Qwen3-Next's 151,936-token vocab): the
# same groups without the \p{M} marks
QWEN2_PRE = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
             r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
PRE_REGEX = {'qwen35': QWEN35_PRE, 'qwen2': QWEN2_PRE}
FRAG_MEMO_BYTES = 32 << 20     # the fragment memo's bound (QwenTokenizer.memo_bytes; a 240K-token agent conversation counts 1.6 MiB)
DEFAULT_BASE_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m.role == 'system' %}{{ m.content }}{{ '\\n\\n' }}"
    "{% elif m.role == 'user' %}User: {{ m.content }}{{ '\\n' }}"
    "{% elif m.role == 'assistant' %}Assistant: {{ m.content }}{{ '\\n' }}"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}Assistant:{% endif %}"
)
_BYTE_TOKEN_RE = re.compile(r'^<0x([0-9A-Fa-f]{2})>$')

# literal-tag marks (template.py writes them, encode_prompt reads them): MARK replaces the '<' of a literal special
# token text, ESC escapes MARK/ESC characters that were already in the input. Both are Unicode private-use.
MARK = ''
ESC = ''
_UNMARK_RE = re.compile('([])|')


def unmark(s):
    """inverse of template.mark_text: MARK -> '<', ESC x -> x"""
    if MARK not in s and ESC not in s:
        return s
    return _UNMARK_RE.sub(lambda m: m.group(1) or '<', s)


def _memo_cost(f, e):
    """a fragment memo entry's bytes (QwenTokenizer._part_ids): its string at 1 byte a character when ASCII, else at 4
    (the most a character takes), its ids at 4 bytes each, 200 for the entry"""
    return (len(f) if f.isascii() else 4 * len(f)) + 4 * len(e) + 200


def _flat(per):
    ids = []
    for e in per:
        ids.extend(e)
    return ids


def bytes_to_unicode():
    """GPT-2 byte-level map: byte -> printable unicode char"""
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class QwenTokenizer:
    def __init__(self, vocab, nfc=False, engine='hf'):
        """engine: 'hf' (the Hugging Face tokenizers library's BPE) or 'own' (caminus.bpe: Caminus's own, the qwen2
        pre-tokenizer only); the special tokens, the marks and the decoding below are this class's either way"""
        if vocab.model != 'gpt2' or vocab.pre not in PRE_REGEX:
            raise ValueError(f'unsupported tokenizer {vocab.model}/{vocab.pre}')
        if engine not in ('hf', 'own'): raise ValueError(f'QwenTokenizer: engine {engine!r} (hf / own)')
        self.engine = engine
        # the fragment memo (_part_ids): a text fragment's ids keyed by the exact string encoded, the least recently used
        # dropped past memo_bytes (counted by _memo_cost); a fragment past memo_bytes on its own is not kept. Agent turns
        # only append, so a request encodes only the fragments the last one did not have. memo_bytes 0: off
        self.memo_bytes = FRAG_MEMO_BYTES
        self._memo, self._memo_n, self._memo_lock = collections.OrderedDict(), 0, threading.Lock()
        self.vocab = vocab
        self.n_vocab = len(vocab.tokens)
        # (a vocabulary without a BOS token, bos_token_id absent: -1 in the GGUF reader, e.g. Qwen3-Coder-Next's: None)
        self.eos_id, self.bos_id = vocab.eos_id, (vocab.bos_id if vocab.bos_id is not None and vocab.bos_id >= 0 else None)
        if engine == 'own':
            from ..bpe import BPE
            self._own = BPE({'tokenizer.ggml.model': vocab.model, 'tokenizer.ggml.pre': vocab.pre, 'tokenizer.ggml.tokens': vocab.tokens,
                             'tokenizer.ggml.token_type': vocab.types, 'tokenizer.ggml.merges': vocab.merges}, nfc=nfc)
            self._bpe = None
        else:
            from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers
            bpe_vocab = {t: i for i, (t, ty) in enumerate(zip(vocab.tokens, vocab.types)) if ty == NORMAL}
            merges = [tuple(m.split(' ')) for m in vocab.merges]
            tk = Tokenizer(models.BPE(vocab=bpe_vocab, merges=merges, ignore_merges=False, fuse_unk=False,
                                      byte_fallback=False))
            if nfc:
                tk.normalizer = normalizers.NFC()
            tk.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Split(Regex(PRE_REGEX[vocab.pre]), behavior='isolated', invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)])
            tk.decoder = decoders.ByteLevel()
            self._bpe = tk
        # special tokens: llama.cpp's cache_special_tokens = CONTROL | USER_DEFINED | UNKNOWN (minus "unused" control)
        self.control = {t: i for i, (t, ty) in enumerate(zip(vocab.tokens, vocab.types))
                        if ty == CONTROL and 'unused' not in t}
        self.user_defined = {t: i for i, (t, ty) in enumerate(zip(vocab.tokens, vocab.types)) if ty == USER_DEFINED}
        self.special = {**self.control, **self.user_defined}         # text -> id
        self.special_ids = set(self.special.values())
        self.unused_ids = {i for i, ty in enumerate(vocab.types) if ty == UNUSED}

        def alt(texts):
            return re.compile('|'.join(re.escape(t) for t in sorted(texts, key=len, reverse=True)))
        self._re_all = alt(self.special)
        self._re_user = alt(self.user_defined) if self.user_defined else None
        # id -> bytes for detokenization
        b2u = bytes_to_unicode()
        u2b = {u: b for b, u in b2u.items()}
        self._bytes = []
        for t, ty in zip(vocab.tokens, vocab.types):
            if ty == NORMAL:
                self._bytes.append(bytes(u2b[c] for c in t))
            elif ty == UNUSED:
                self._bytes.append(b'')                  # llama.cpp token_to_piece prints nothing for UNUSED
            else:
                self._bytes.append(t.encode('utf-8'))

    @classmethod
    def from_gguf(cls, path, **kw):
        return cls(load_gguf_vocab(path), **kw)

    # ------------------------------------------------------------------------------------------------ encode
    def encode_plain(self, text):
        """BPE only: no special-token matching at all (the text is ordinary text)"""
        if not text:
            return []
        if self._bpe is None:
            return self._own.encode(text, special=False)
        return self._bpe.encode(text, add_special_tokens=False).ids

    def _split(self, text, parse_special):
        """[(is_special, str_or_id, end)] in order, llama.cpp tokenizer_st_partition semantics; end: the part's end offset
        in text"""
        rx = self._re_all if parse_special else self._re_user
        out, pos = [], 0
        if rx is not None:
            for m in rx.finditer(text):
                if m.start() > pos:
                    out.append((False, text[pos:m.start()], m.start()))
                out.append((True, self.special[m.group(0)], m.end()))
                pos = m.end()
        if pos < len(text):
            out.append((False, text[pos:], len(text)))
        return out

    def _part_ids(self, parts, fragment_fn=None):
        """each part's ids: [id] for a special token, a text fragment's BPE ids (every fragment encoded on its own)"""
        frags = [p for sp, p, _ in parts if not sp]
        if fragment_fn is not None:
            frags = [fragment_fn(f) for f in frags]
        memo = self._memo if self.memo_bytes > 0 else None
        if memo is None:
            enc = self._bpe_encode(frags)
        else:
            with self._memo_lock:
                enc = [memo.get(f) for f in frags]
                for f, e in zip(frags, enc):
                    if e is not None: memo.move_to_end(f)
            miss = list({f: None for f, e in zip(frags, enc) if e is None})    # (each new fragment once, in order)
            if miss:
                got = dict(zip(miss, (array('i', e) for e in self._bpe_encode(miss))))
                enc = [got[f] if e is None else e for f, e in zip(frags, enc)]
                with self._memo_lock:
                    for f, e in got.items():
                        c = _memo_cost(f, e)
                        if f not in memo and c <= self.memo_bytes:    # (one past the cap alone would evict all, then itself)
                            memo[f] = e
                            self._memo_n += c
                    while self._memo_n > self.memo_bytes and memo:
                        f, e = memo.popitem(last=False)
                        self._memo_n -= _memo_cost(f, e)
        it = iter(enc)
        return [[p] if sp else next(it) for sp, p, _ in parts]

    def _bpe_encode(self, frags):
        """each text fragment's BPE ids, every fragment encoded on its own"""
        if self._bpe is None:
            return [self._own.encode(f, special=False) for f in frags]
        return [e.ids for e in self._bpe.encode_batch(frags, add_special_tokens=False)] if frags else []

    def _encode_parts(self, parts, fragment_fn=None):
        return _flat(self._part_ids(parts, fragment_fn))

    def encode(self, text, parse_special=True):
        """llama_tokenize(text, add_special=False, parse_special) equivalent"""
        return self._encode_parts(self._split(text, parse_special))

    def encode_prompt(self, marked_text):
        """a rendered prompt that may carry literal-tag marks: special tokens only where the template wrote them,
        literal tags (marked) encoded as plain text in the context of their fragment"""
        return self._encode_parts(self._split(marked_text, True), unmark)

    def encode_prompt_cuts(self, marked_text, cuts):
        """(encode_prompt(marked_text), [n per cut]): n = len(encode_prompt(marked_text[:cut])) when those ids are a prefix of
        the prompt's, else None, from the one encode. Each text fragment between two special tokens encodes on its own,
        so a cut at a part's boundary is the sum of the parts' lengths before it; a cut inside a text fragment adds the
        encoding of that fragment's head, checked against the prompt's ids there (as the whole prefix's encoding would be:
        the parts before it are the same); a cut inside a special token's text, where the prefix's own split can differ,
        encodes the prefix whole"""
        parts = self._split(marked_text, True)
        per = self._part_ids(parts, unmark)
        ids = _flat(per)
        out = []
        for c in cuts:
            n, start, at = 0, 0, None
            for (sp, p, end), e in zip(parts, per):
                if end <= c:
                    n, start = n + len(e), end
                    continue
                if c <= start:
                    at = n
                elif sp:
                    t = self.encode_prompt(marked_text[:c])
                    at = len(t) if ids[:len(t)] == t else None
                else:
                    t = self.encode_plain(unmark(marked_text[start:c]))
                    at = n + len(t) if ids[n:n + len(t)] == t else None
                break
            else:
                at = n
            out.append(at)
        return ids, out

    # ------------------------------------------------------------------------------------------------ decode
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



def _alt_re(texts):
    if not texts:
        return None
    return re.compile('|'.join(re.escape(t) for t in sorted(texts, key=len, reverse=True)))


def _tok_str(v):
    if isinstance(v, dict):
        return v.get('content')
    return v if isinstance(v, str) else None


def _tok_ids_list(v):
    if isinstance(v, (list, tuple)):
        out = []
        for x in v:
            if not isinstance(x, bool) and x is not None:
                try:
                    i = int(x)
                    if i >= 0:
                        out.append(i)
                except (TypeError, ValueError):
                    pass
        return out
    if isinstance(v, bool) or v is None:
        return []
    try:
        i = int(v)
        return [i] if i >= 0 else []
    except (TypeError, ValueError):
        return []


def _tok_id(v):
    ids = _tok_ids_list(v)
    return ids[0] if ids else None


def _decoder_steps(dec):
    if not isinstance(dec, dict):
        return []
    if dec.get('type') == 'Sequence':
        out = []
        for step in dec.get('decoders') or ():
            out.extend(_decoder_steps(step))
        return out
    return [dec]


class HFTokenizer:
    """HuggingFace tokenizer.json + tokenizer_config.json tokenizer matching QwenTokenizer's serving interface.

    Supports ByteLevel BPE (e.g. Muse-Glimmer) and Llama / SentencePiece BPE tokenizers (▁ -> space, <0xXX> byte fallback,
    optional leading-space strip from tokenizer.json's Strip decoder), nested text_config in config.json, multi-EOS lists
    from generation_config.json (self.eos_ids), and standalone chat_template.jinja. Uses Rust `tokenizers` for plain BPE
    fragments and Python special-token partitioning so literal-tag marking and prefix cuts behave like QwenTokenizer."""

    def __init__(self, tk, plain_tk, vocab, control, user_defined, token_bytes,
                 strip_leading_space=False, eos_ids=()):
        self.engine = 'hf'
        self._tk = tk
        self._plain_tk = plain_tk
        self.memo_bytes = FRAG_MEMO_BYTES
        self._memo, self._memo_n, self._memo_lock = collections.OrderedDict(), 0, threading.Lock()
        self.vocab = vocab
        self.n_vocab = len(vocab.tokens)
        self.eos_id = vocab.eos_id if vocab.eos_id is not None and vocab.eos_id >= 0 else None
        self.eos_ids = tuple(int(x) for x in eos_ids) if eos_ids else ((self.eos_id,) if self.eos_id is not None else ())
        self.bos_id = vocab.bos_id if vocab.bos_id is not None and vocab.bos_id >= 0 else None
        self.control = dict(control)
        self.user_defined = dict(user_defined)
        self.special = {**self.control, **self.user_defined}
        self.special_ids = set(self.special.values())
        self.unused_ids = {i for i, ty in enumerate(vocab.types) if ty == UNUSED}
        self._re_all = _alt_re(self.special)
        self._re_user = _alt_re(self.user_defined)
        self._bytes = list(token_bytes)
        self._strip_leading_space = bool(strip_leading_space)

    @classmethod
    def from_dir(cls, model_dir):
        from tokenizers import Tokenizer
        tok_path = os.path.join(model_dir, 'tokenizer.json')
        if not os.path.isfile(tok_path):
            raise FileNotFoundError(f'HFTokenizer.from_dir: missing {tok_path}')
        with open(tok_path, encoding='utf-8') as f:
            cfg = json.load(f)
        tk = Tokenizer.from_file(tok_path)
        plain_cfg = dict(cfg, added_tokens=[])
        plain_tk = Tokenizer.from_str(json.dumps(plain_cfg))

        tok_cfg, model_cfg, gen_cfg = {}, {}, {}
        for fn, target in (('tokenizer_config.json', tok_cfg), ('config.json', model_cfg), ('generation_config.json', gen_cfg)):
            p = os.path.join(model_dir, fn)
            if os.path.isfile(p):
                with open(p, encoding='utf-8') as f:
                    target.update(json.load(f))
        text_cfg = model_cfg.get('text_config') if isinstance(model_cfg.get('text_config'), dict) else {}

        n_vocab = tk.get_vocab_size(with_added_tokens=True)
        tokens = [tk.id_to_token(i) or '' for i in range(n_vocab)]

        def resolve_ids(id_key, tok_key):
            out = []
            for src in (gen_cfg, tok_cfg, text_cfg, model_cfg):
                for x in _tok_ids_list(src.get(id_key)):
                    if 0 <= x < n_vocab and x not in out:
                        out.append(x)
            if not out:
                s = _tok_str(tok_cfg.get(tok_key))
                if s is not None:
                    i = tk.token_to_id(s)
                    if i is not None and 0 <= i < n_vocab:
                        out.append(int(i))
            return out

        bos_ids = resolve_ids('bos_token_id', 'bos_token')
        eos_ids = resolve_ids('eos_token_id', 'eos_token')
        pad_ids = resolve_ids('pad_token_id', 'pad_token')
        unk_ids = resolve_ids('unk_token_id', 'unk_token')
        bos_id = bos_ids[0] if bos_ids else None
        eos_id = eos_ids[0] if eos_ids else None
        pad_id = pad_ids[0] if pad_ids else None
        unk_id = unk_ids[0] if unk_ids else None

        control, user_defined = {}, {}
        for item in cfg.get('added_tokens') or ():
            tid, content = item.get('id'), item.get('content')
            if isinstance(tid, int) and 0 <= tid < n_vocab and isinstance(content, str) and content:
                if item.get('special', False):
                    control[content] = tid
                else:
                    user_defined[content] = tid
        for k, item in (tok_cfg.get('added_tokens_decoder') or {}).items():
            try:
                tid = int(k)
            except (TypeError, ValueError):
                continue
            content = item.get('content') if isinstance(item, dict) else None
            if 0 <= tid < n_vocab and isinstance(content, str) and content:
                if item.get('special', False):
                    control.setdefault(content, tid)
                elif content not in control:
                    user_defined.setdefault(content, tid)
        for tid in tuple(bos_ids) + tuple(eos_ids) + tuple(unk_ids) + tuple(pad_ids):
            if 0 <= tid < n_vocab and tokens[tid] and tokens[tid] not in user_defined:
                control.setdefault(tokens[tid], tid)

        steps = _decoder_steps(cfg.get('decoder'))
        is_byte_level = any(s.get('type') == 'ByteLevel' for s in steps)
        is_metaspace = any(
            s.get('type') == 'Metaspace'
            or (s.get('type') == 'Replace' and isinstance(s.get('pattern'), dict)
                and s['pattern'].get('String') == '\u2581' and s.get('content') == ' ')
            for s in steps
        )
        has_byte_fallback = (
            any(s.get('type') == 'ByteFallback' for s in steps)
            or bool((cfg.get('model') or {}).get('byte_fallback'))
        )
        strip_leading_space = any(
            s.get('type') == 'Strip' and s.get('content') == ' ' and int(s.get('start') or 0) > 0
            for s in steps
        )

        ctrl_ids = set(control.values())
        udef_ids = set(user_defined.values())
        types = []
        u2b = {u: b for b, u in bytes_to_unicode().items()} if is_byte_level else None
        raw_bytes = []
        for i, t in enumerate(tokens):
            if i in ctrl_ids:
                types.append(CONTROL)
                raw_bytes.append(t.encode('utf-8'))
            elif i in udef_ids:
                types.append(USER_DEFINED)
                raw_bytes.append(t.encode('utf-8'))
            elif has_byte_fallback and _BYTE_TOKEN_RE.match(t):
                types.append(BYTE)
                raw_bytes.append(bytes([int(t[3:5], 16)]))
            else:
                types.append(NORMAL)
                if is_byte_level and all(c in u2b for c in t):
                    raw_bytes.append(bytes(u2b[c] for c in t))
                elif is_metaspace:
                    raw_bytes.append(t.replace('\u2581', ' ').encode('utf-8'))
                else:
                    raw_bytes.append(t.encode('utf-8'))

        tpl = tok_cfg.get('chat_template')
        if isinstance(tpl, list):
            tpl = (next((x.get('template') for x in tpl if isinstance(x, dict) and x.get('name') == 'default' and x.get('template')), None)
                   or next((x.get('template') for x in tpl if isinstance(x, dict) and x.get('template')), None))
        if not isinstance(tpl, str) or not tpl.strip():
            jinja_path = os.path.join(model_dir, 'chat_template.jinja')
            if os.path.isfile(jinja_path):
                with open(jinja_path, encoding='utf-8') as f:
                    tpl = f.read()
        if not isinstance(tpl, str) or not tpl.strip():
            tpl = DEFAULT_BASE_CHAT_TEMPLATE

        vocab = Vocab(
            tokens=tokens,
            types=types,
            merges=[],
            pre='hf',
            model='hf',
            chat_template=tpl,
            eos_id=-1 if eos_id is None else int(eos_id),
            bos_id=-1 if bos_id is None else int(bos_id),
            pad_id=-1 if pad_id is None else int(pad_id),
            add_bos=bool(tok_cfg.get('add_bos_token', False)),
            meta={},
        )
        return cls(tk, plain_tk, vocab, control, user_defined, raw_bytes,
                   strip_leading_space=strip_leading_space, eos_ids=eos_ids)

    # ------------------------------------------------------------------------------------------------ encode
    def encode_plain(self, text):
        """plain BPE only: no special-token matching (ordinary text)"""
        if not text:
            return []
        return self._plain_tk.encode(text, add_special_tokens=False).ids

    def _split(self, text, parse_special):
        rx = self._re_all if parse_special else self._re_user
        out, pos = [], 0
        if rx is not None:
            for m in rx.finditer(text):
                if m.start() > pos:
                    out.append((False, text[pos:m.start()], m.start()))
                out.append((True, self.special[m.group(0)], m.end()))
                pos = m.end()
        if pos < len(text):
            out.append((False, text[pos:], len(text)))
        return out

    def _bpe_encode(self, frags):
        return [e.ids for e in self._plain_tk.encode_batch(frags, add_special_tokens=False)] if frags else []

    def _part_ids(self, parts, fragment_fn=None):
        frags = [p for sp, p, _ in parts if not sp]
        if fragment_fn is not None:
            frags = [fragment_fn(f) for f in frags]
        memo = self._memo if self.memo_bytes > 0 else None
        if memo is None:
            enc = self._bpe_encode(frags)
        else:
            with self._memo_lock:
                enc = [memo.get(f) for f in frags]
                for f, e in zip(frags, enc):
                    if e is not None:
                        memo.move_to_end(f)
            miss = list({f: None for f, e in zip(frags, enc) if e is None})
            if miss:
                got = dict(zip(miss, (array('i', e) for e in self._bpe_encode(miss))))
                enc = [got[f] if e is None else e for f, e in zip(frags, enc)]
                with self._memo_lock:
                    for f, e in got.items():
                        c = _memo_cost(f, e)
                        if f not in memo and c <= self.memo_bytes:
                            memo[f] = e
                            self._memo_n += c
                    while self._memo_n > self.memo_bytes and memo:
                        f, e = memo.popitem(last=False)
                        self._memo_n -= _memo_cost(f, e)
        it = iter(enc)
        return [[p] if sp else next(it) for sp, p, _ in parts]

    def _encode_parts(self, parts, fragment_fn=None):
        return _flat(self._part_ids(parts, fragment_fn))

    def encode(self, text, parse_special=True):
        if not text:
            return []
        return self._encode_parts(self._split(text, parse_special))

    def encode_prompt(self, marked_text):
        if not marked_text:
            return []
        return self._encode_parts(self._split(marked_text, True), unmark)

    def encode_prompt_cuts(self, marked_text, cuts):
        parts = self._split(marked_text, True)
        per = self._part_ids(parts, unmark)
        ids = _flat(per)
        out = []
        for c in cuts:
            n, start, at = 0, 0, None
            for (sp, p, end), e in zip(parts, per):
                if end <= c:
                    n, start = n + len(e), end
                    continue
                if c <= start:
                    at = n
                elif sp:
                    t = self.encode_prompt(marked_text[:c])
                    at = len(t) if ids[:len(t)] == t else None
                else:
                    t = self.encode_plain(unmark(marked_text[start:c]))
                    at = n + len(t) if ids[n:n + len(t)] == t else None
                break
            else:
                at = n
            out.append(at)
        return ids, out

    # ------------------------------------------------------------------------------------------------ decode
    def token_bytes(self, i):
        return self._bytes[i]

    def decode_bytes(self, ids, skip_special=False):
        if skip_special:
            return b''.join(self._bytes[i] for i in ids if i not in self.special_ids)
        return b''.join(self._bytes[i] for i in ids)

    def decode(self, ids, skip_special=False):
        b = self.decode_bytes(ids, skip_special)
        if self._strip_leading_space and b.startswith(b' '):
            b = b[1:]
        return b.decode('utf-8', errors='replace')

    def stream_decoder(self, skip_special=False):
        return StreamDecoder(self, skip_special)


class StreamDecoder:
    """Incremental detokenizer: feed ids, get text. Bytes of an incomplete UTF-8 sequence are held until the
    sequence completes (a token can end inside a multi-byte character); invalid bytes become U+FFFD exactly as a
    one-shot decode with errors='replace' would. flush() returns what is left at the end of the stream."""

    def __init__(self, tok, skip_special=False):
        self.tok = tok
        self.skip_special = skip_special
        self._dec = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self._strip_leading = bool(getattr(tok, '_strip_leading_space', False))

    def feed(self, ids):
        if isinstance(ids, int):
            ids = (ids,)
        b = self.tok.decode_bytes(ids, self.skip_special)
        if self._strip_leading and b:
            self._strip_leading = False
            if b.startswith(b' '):
                b = b[1:]
        return self._dec.decode(b, final=False)

    def flush(self):
        return self._dec.decode(b'', final=True)

    @property
    def pending(self):
        """number of held bytes (an incomplete UTF-8 sequence)"""
        return len(self._dec.getstate()[0])
