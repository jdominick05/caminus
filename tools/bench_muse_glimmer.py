"""Reproducible Muse-Glimmer-1.5-30B-INT4 (+ official DFlash-2 assistant) decode & serving benchmark.

Races Strata's 317.5 tok/s speculative target with Muse-Glimmer's verified generation_config.json
sampling defaults (--temperature 1.0 --top-p 0.95 --top-k 64 --block-size 8; toggle 16 with --block-size 16), supporting:
  * plain decode baseline (T = 1 target decode)
  * DFlash-2 speculative decode (default block_size = 8 -> k = 7 drafts/round, toggle 16, exact Philox verification)
  * optional live HTTP /v1/chat/completions SSE benchmark (Channel/ATEM parsing + TTFT + decode tok/s)
  * --cpu-smoke: 0-GPU CI validation on synthetic target + assistant + mock HTTP server

Examples:
  # 0-GPU CPU smoke (CI validation)
  python -I tools/bench_muse_glimmer.py --cpu-smoke

  # GPU benchmark on isolated card (e.g. RX 7900 XT)
  HIP_VISIBLE_DEVICES=1 python -I tools/bench_muse_glimmer.py \\
      --model <Muse-Glimmer-1.5-30B-INT4> --dflash <Muse-Glimmer-1.5-30B-INT4-assistant> \\
      --mode both --verify-exact

  # Live HTTP SSE serving benchmark
  HIP_VISIBLE_DEVICES=1 python -I tools/bench_muse_glimmer.py \\
      --model <Muse-Glimmer-1.5-30B-INT4> --dflash <Muse-Glimmer-1.5-30B-INT4-assistant> \\
      --mode http --max-new 256
"""
import argparse
import http.client
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'python'))

STRATA_TARGET_TPS = 317.5

DEFAULT_USER_PROMPT = (
    'Write a clean, well-documented Python implementation of a thread-safe LRU cache with '
    'O(1) get/put operations, optional TTL expiration, and a short usage example.'
)

DEFAULT_SYSTEM_PROMPT = 'You are a concise, accurate coding assistant.'


def _parse_sse_stream(raw_bytes):
    events = []
    for block in raw_bytes.decode('utf-8', errors='replace').split('\n\n'):
        if not block.strip():
            continue
        ev, data_lines = None, []
        for line in block.split('\n'):
            if line.startswith('event:'):
                ev = line[6:].strip()
            elif line.startswith('data:'):
                data_lines.append(line[5:].lstrip(' '))
        if data_lines:
            events.append((ev, '\n'.join(data_lines)))
    return events


def _leaked_tags(text):
    bad = ('<|start|>', '<|message|>', '<|eom|>', '<|eot|>', '<|end_of_text|>', '<atem:')
    return [b for b in bad if b in (text or '')]


def _make_sampler(args):
    from caminus.serve.sampler import Sampler, SamplingParams
    prm = SamplingParams(
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        top_k=int(args.top_k),
        min_p=float(args.min_p),
        seed=int(args.seed),
    )
    return Sampler(prm), prm


def _build_prompt_ids(tok, args):
    from caminus.serve.template import PromptBuilder
    builder = PromptBuilder.from_tokenizer(tok)
    msgs = [
        {'role': 'system', 'content': DEFAULT_SYSTEM_PROMPT},
        {'role': 'user', 'content': args.prompt},
    ]
    kw = {'reasoning_effort': args.reasoning_effort}
    marked = builder.render_marked(msgs, kwargs=kw, add_generation_prompt=True)
    ids = tok.encode_prompt(marked)
    if tok.bos_id is not None and (not ids or ids[0] != tok.bos_id):
        ids = [tok.bos_id] + ids
    return ids, msgs


def _run_http_bench(srv, model_id, msgs, args):
    body = {
        'model': model_id,
        'messages': msgs,
        'max_tokens': int(args.max_new),
        'temperature': float(args.temperature),
        'top_p': float(args.top_p),
        'top_k': int(args.top_k),
        'seed': int(args.seed),
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    payload = json.dumps(body).encode('utf-8')
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection('127.0.0.1', srv.port, timeout=300)
    conn.request('POST', '/v1/chat/completions', payload, {'Content-Type': 'application/json'})
    resp = conn.getresponse()
    t_first = None
    chunks_raw = []
    while True:
        part = resp.read(1024)
        if not part:
            break
        if t_first is None:
            t_first = time.perf_counter()
        chunks_raw.append(part)
    t_end = time.perf_counter()
    status = resp.status
    conn.close()
    if status != 200:
        raise RuntimeError(f'HTTP /v1/chat/completions returned {status}: {b"".join(chunks_raw)[:400]!r}')

    from caminus.serve import deltas as D
    evs = _parse_sse_stream(b''.join(chunks_raw))
    chunks = [json.loads(d) for _, d in evs if d != '[DONE]']
    acc = D.apply_openai_deltas([c['choices'][0]['delta'] for c in chunks if c.get('choices')])
    timings = next((c['timings'] for c in reversed(chunks) if c.get('timings')), {})
    usage = next((c['usage'] for c in reversed(chunks) if c.get('usage')), {})
    fin = next((c['choices'][0]['finish_reason'] for c in reversed(chunks)
                if c.get('choices') and c['choices'][0].get('finish_reason')), None)
    leaks = _leaked_tags(acc['reasoning_content']) + _leaked_tags(acc['content'])
    return {
        'status': status,
        'wall_s': round(t_end - t0, 4),
        'ttft_ms': round(((t_first or t_end) - t0) * 1e3, 2),
        'finish_reason': fin,
        'usage': usage,
        'timings': timings,
        'reasoning_chars': len(acc['reasoning_content']),
        'content_chars': len(acc['content']),
        'tool_calls': len(acc['tool_calls']),
        'leaked_tags': leaks,
        'decode_tps': timings.get('predicted_per_second') or timings.get('decode_tps') or 0.0,
    }


def run_cpu_smoke(args):
    """0-GPU CI validation: synthetic target + DFlash-2 non-greedy parity + live HTTP SSE Channel/ATEM smoke."""
    import numpy as np
    from caminus import ref_muse_glimmer as ref_mg
    from caminus import ref_muse_glimmer_dflash as ref_df
    from caminus.decode.dflash_mg import MuseGlimmerDFlashSession, generate_plain
    from caminus.serve.engine import MockSession
    from caminus.serve.mock_engine import ScriptedEngine
    from caminus.serve.server import K3Server
    from caminus.serve.template import ChatTemplate, PromptBuilder
    from caminus.serve.vocab import CONTROL, NORMAL, Vocab

    # 1. Synthetic Muse-Glimmer target + DFlash-2 assistant non-greedy exactness at T=1.0, top_p=0.95, top_k=64
    rng = np.random.default_rng(77)
    nl_tgt, nl_df, D, ffn, nh, nkv, hd, vocab, W = 4, 2, 256, 512, 2, 1, 128, 128, 16
    block_size = min(int(args.block_size), 16)
    tap_layers = (1, 3)
    layer_types = ['sliding_attention', 'sliding_attention', 'sliding_attention', 'full_attention']
    tgt_cfg = {
        'model_type': 'muse_glimmer',
        'text_config': {
            'hidden_size': D, 'intermediate_size': ffn, 'num_hidden_layers': nl_tgt,
            'num_attention_heads': nh, 'num_key_value_heads': nkv, 'head_dim': hd,
            'vocab_size': vocab, 'max_position_embeddings': 512, 'sliding_window': W,
            'rms_norm_eps': 1e-5, 'post_norm_eps': 1e-8, 'qk_scale_factor': 3.87,
            'output_multiplier': 0.19611613513818404, 'final_logit_softcapping': 20.0,
            'rope_parameters': {'rope_theta': 500000.0}, 'layer_types': layer_types,
            'layer_rope_theta': [500000.0, 500000.0, 500000.0, 0.0],
            'bos_token_id': 1, 'eos_token_id': [2, 3], 'pad_token_id': 0,
        },
    }
    asst_cfg = {
        'model_type': 'qwen3', 'hidden_size': D, 'intermediate_size': ffn,
        'num_hidden_layers': nl_df, 'num_attention_heads': nh, 'num_key_value_heads': nkv,
        'head_dim': hd, 'rms_norm_eps': 1e-5, 'rope_parameters': {'rope_theta': 500000.0},
        'vocab_size': vocab, 'sliding_window': W, 'is_causal': False,
        'dflash_config': {
            'block_size': block_size, 'mask_token_id': vocab - 1, 'target_layer_ids': list(tap_layers),
            'conv_kernel_size': 2, 'conv_group_size': 16, 'selector_rank': 32, 'selector_top_k': 16,
        },
    }

    def fq4_mat(rows, cols, scale=0.05):
        w = rng.normal(0.0, scale, size=(rows, cols)).astype(np.float32)
        return ref_mg.quantize_fq4(w, group_size=256)

    def put_fq4(store, prefix, rows, cols, scale=0.05):
        wp, ws, wo = fq4_mat(rows, cols, scale)
        store[prefix + '.weight_packed'] = wp
        store[prefix + '.weight_scale'] = ws
        store[prefix + '.weight_offset'] = wo

    tw = {}
    put_fq4(tw, 'model.language_model.embed_tokens', vocab, D, scale=0.2)
    put_fq4(tw, 'lm_head', vocab, D, scale=0.2)
    tw['model.language_model.norm.weight'] = np.ones(D, dtype=np.float32)
    q_dim, kv_dim = nh * hd, nkv * hd
    for il in range(nl_tgt):
        p = f'model.language_model.layers.{il}'
        for nm in ('input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm', 'post_feedforward_layernorm'):
            tw[f'{p}.{nm}.weight'] = np.zeros(D, dtype=np.float32)
        put_fq4(tw, f'{p}.self_attn.q_proj', q_dim, D)
        put_fq4(tw, f'{p}.self_attn.k_proj', kv_dim, D)
        put_fq4(tw, f'{p}.self_attn.v_proj', kv_dim, D)
        put_fq4(tw, f'{p}.self_attn.gate_proj', q_dim, D)
        put_fq4(tw, f'{p}.self_attn.o_proj', D, q_dim)
        put_fq4(tw, f'{p}.mlp.gate_proj', ffn, D)
        put_fq4(tw, f'{p}.mlp.up_proj', ffn, D)
        put_fq4(tw, f'{p}.mlp.down_proj', D, ffn)

    aw = {}
    put_fq4(aw, 'fc', D, len(tap_layers) * D)
    aw['hidden_norm.weight'] = np.ones(D, dtype=np.float32)
    aw['norm.weight'] = np.ones(D, dtype=np.float32)
    aw['candidate_selector.hidden_projection.weight'] = rng.normal(0, 0.05, (32, D)).astype(np.float32)
    aw['candidate_selector.predecessor_codebook'] = rng.normal(0, 0.05, (vocab, 32)).astype(np.float32)
    aw['candidate_selector.successor_codebook'] = rng.normal(0, 0.05, (vocab, 32)).astype(np.float32)
    cp = 2 * 2 * (D // 16)
    for il in range(nl_df):
        p = f'layers.{il}'
        aw[f'{p}.input_layernorm.weight'] = np.ones(D, dtype=np.float32)
        aw[f'{p}.post_attention_layernorm.weight'] = np.ones(D, dtype=np.float32)
        aw[f'{p}.self_attn.q_norm.weight'] = np.ones(hd, dtype=np.float32)
        aw[f'{p}.self_attn.k_norm.weight'] = np.ones(hd, dtype=np.float32)
        aw[f'{p}.attention_conv.base_kernel'] = np.zeros((2, 2, D), dtype=np.float32)
        aw[f'{p}.attention_conv.base_kernel'][:, 0, :] = 1.0
        aw[f'{p}.mlp_conv.base_kernel'] = np.zeros((2, 2, D), dtype=np.float32)
        aw[f'{p}.mlp_conv.base_kernel'][:, 0, :] = 1.0
        aw[f'{p}.attention_conv.kernel_projection.weight'] = rng.normal(0, 0.02, (cp, D)).astype(np.float32)
        aw[f'{p}.mlp_conv.kernel_projection.weight'] = rng.normal(0, 0.02, (cp, D)).astype(np.float32)
        put_fq4(aw, f'{p}.self_attn.q_proj', q_dim, D)
        put_fq4(aw, f'{p}.self_attn.k_proj', kv_dim, D)
        put_fq4(aw, f'{p}.self_attn.v_proj', kv_dim, D)
        put_fq4(aw, f'{p}.self_attn.o_proj', D, q_dim)
        put_fq4(aw, f'{p}.mlp.gate_proj', ffn, D)
        put_fq4(aw, f'{p}.mlp.up_proj', ffn, D)
        put_fq4(aw, f'{p}.mlp.down_proj', D, ffn)

    tgt_ref = ref_mg.MuseGlimmerRef(tgt_cfg, tw, max_ctx=256)
    df_ref = ref_df.MuseGlimmerDFlashRef.from_target_ref(asst_cfg, aw, tgt_ref)
    sampler, prm = _make_sampler(args)
    prompt_ids = [1, 5, 11, 23, 37, 41]
    n_new = min(int(args.max_new), 20)
    plain_ids, plain_stats = generate_plain(tgt_ref, prompt_ids, n_new, sampler=sampler, stop_ids=(2, 3))
    sess_df = MuseGlimmerDFlashSession(tgt_ref, df_ref, k=block_size - 1, sampler=sampler)
    spec_ids, spec_stats = sess_df.generate(prompt_ids, n_new, stop_ids=(2, 3))
    if plain_ids != spec_ids:
        raise AssertionError(f'cpu-smoke non-greedy mismatch: plain={plain_ids} != spec={spec_ids}')

    # 2. Mock HTTP /v1/chat/completions SSE smoke with Muse-Glimmer channel + ATEM tokens
    mini_tpl = (
        '{{- bos_token -}}{%- for m in messages -%}'
        '<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>'
        '{%- endfor -%}{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}'
    )

    class _MiniByteTok:
        def __init__(self):
            toks = [chr(i) for i in range(128)] + ['<|begin_of_text|>', '<|end_of_text|>', '<|eom|>', '<|eot|>', '<|start|>', '<|message|>']
            self.bos_id = 128
            self.eos_id = 129
            self.eos_ids = (129, 131)
            self.control = {t: 128 + idx for idx, t in enumerate(toks[128:])}
            self.user_defined = {}
            self.special = dict(self.control)
            self.special_ids = set(self.special.values())
            self.n_vocab = len(toks)
            self._bytes = [t.encode('utf-8') for t in toks]
            self.vocab = Vocab(tokens=toks, types=[NORMAL] * 128 + [CONTROL] * 6, merges=[], pre='byte',
                               model='byte', chat_template=mini_tpl, eos_id=129, bos_id=128, pad_id=0)

        def encode(self, s, parse_special=True):
            out, i = [], 0
            while i < len(s):
                hit = None
                if parse_special:
                    for tag, tid in self.special.items():
                        if s.startswith(tag, i):
                            hit = (tag, tid)
                            break
                if hit is not None:
                    out.append(hit[1])
                    i += len(hit[0])
                else:
                    out.append(ord(s[i]) if ord(s[i]) < 128 else ord('?'))
                    i += 1
            return out

        def encode_prompt(self, s):
            return self.encode(s, parse_special=True)

        def encode_prompt_cuts(self, s, cuts):
            ids = self.encode_prompt(s)
            return ids, [len(self.encode_prompt(s[:c])) for c in cuts]

        def token_bytes(self, tid):
            return self._bytes[tid]

        def decode_bytes(self, ids, skip_special=False):
            parts = []
            for tid in ids:
                if skip_special and tid in self.special_ids:
                    continue
                parts.append(self._bytes[tid])
            return b''.join(parts)

        def decode(self, ids, skip_special=False):
            return self.decode_bytes(ids, skip_special).decode('utf-8', errors='replace')

    from caminus import arch as _arch
    tok = _MiniByteTok()
    _arch.ARCHS['muse_glimmer'].set_ids('muse-glimmer-30b', tok)
    eng = ScriptedEngine(ntok=1, vocab=tok.n_vocab, eos_id=131)
    msess = MockSession(eng, max_ctx=4096, eos_ids=(129, 131))
    bldr = PromptBuilder(ChatTemplate(mini_tpl, bos_token='<|begin_of_text|>', eos_token='<|end_of_text|>'),
                         tok, mark_literals=False)
    srv = K3Server(msess, tok, port=0, builder=bldr, proc_name=None, sampling=prm,
                   model_alias='muse-glimmer-30b', parser_format='muse_glimmer').start()
    try:
        msgs = [{'role': 'user', 'content': 'Hi'}]
        p = bldr.build(msgs, model='muse-glimmer-30b')
        reply_wire = ' to=self<|message|>Plan briefly.<|eom|><|start|>assistant to=user<|message|>Hello from Muse-Glimmer!<|eot|>'
        eng.register(p.ids, tok.encode(reply_wire))
        http_res = _run_http_bench(srv, 'muse-glimmer-30b', msgs, argparse.Namespace(
            max_new=128, temperature=0.0, top_p=0.95, top_k=64, seed=args.seed,
        ))
    finally:
        srv.stop()

    if http_res['leaked_tags'] or http_res['reasoning_chars'] == 0 or http_res['content_chars'] == 0:
        raise AssertionError(f'cpu-smoke HTTP SSE failed: {http_res}')

    report = {
        'mode': 'cpu-smoke',
        'sampling': {'temperature': prm.temperature, 'top_p': prm.top_p, 'top_k': prm.top_k, 'seed': prm.seed},
        'block_size': block_size,
        'exact_match': True,
        'tokens': len(spec_ids),
        'plain_stats': plain_stats,
        'spec_stats': spec_stats,
        'http_smoke': http_res,
    }
    print(json.dumps(report, indent=2) if args.json else (
        f'bench_muse_glimmer (cpu-smoke): exact_match=True ({len(spec_ids)} tok, T={prm.temperature}, '
        f'top_p={prm.top_p}, top_k={prm.top_k}, block_size={block_size}); '
        f'HTTP SSE ok (reasoning={http_res["reasoning_chars"]}ch, content={http_res["content_chars"]}ch, leaks=0)'
    ), flush=True)
    print('RESULT PASS', flush=True)
    return 0


def run_gpu_bench(args):
    """GPU benchmark on Muse-Glimmer-1.5-30B-INT4 + optional official DFlash-2 assistant."""
    import torch
    from caminus.decode.dflash_mg import (
        MuseGlimmerDFlashDrafter,
        MuseGlimmerDFlashSession,
        MuseGlimmerServeSession,
        generate_plain,
    )
    from caminus.engine.muse_glimmer import MuseGlimmerEngine
    from caminus.engine.muse_glimmer_dflash import MuseGlimmerDFlash
    from caminus.serve.server import K3Server
    from caminus.serve.template import PromptBuilder, set_model_alias
    from caminus.serve.tokenizer import HFTokenizer

    if not args.model or not os.path.isdir(args.model):
        raise SystemExit('--model must point to a Muse-Glimmer HuggingFace directory (or pass --cpu-smoke)')
    need_df = args.mode in ('dflash', 'both') or (args.mode == 'http' and bool(args.dflash))
    if need_df and (not args.dflash or not os.path.isdir(args.dflash)):
        raise SystemExit('--dflash must point to the Muse-Glimmer DFlash-2 assistant directory')

    block_size = int(args.block_size)
    k_draft = block_size - 1
    if not 2 <= block_size <= 16:
        raise SystemExit(f'--block-size must be in 2..16 (got {block_size})')

    tok = HFTokenizer.from_dir(args.model)
    eos_ids = tuple(tok.eos_ids) if getattr(tok, 'eos_ids', ()) else (200001, 200008)
    prompt_ids, msgs = _build_prompt_ids(tok, args)
    sampler, prm = _make_sampler(args)

    t_load0 = time.perf_counter()
    extra_mib = MuseGlimmerDFlash.need_mib(args.dflash, vocab=tok.n_vocab, T=block_size) if need_df else 0.0
    target = MuseGlimmerEngine(args.model, device=0, max_ctx=int(args.max_ctx), spec_T=block_size,
                               vram_extra_mib=extra_mib)
    df = MuseGlimmerDFlash(args.dflash, target, T=block_size) if need_df else None
    load_s = time.perf_counter() - t_load0
    gpu_name = torch.cuda.get_device_name(0)

    print(f'Loaded Muse-Glimmer on {gpu_name} in {load_s:.1f}s (prompt={len(prompt_ids)} tok, '
          f'T={prm.temperature}, top_p={prm.top_p}, top_k={prm.top_k}, block_size={block_size})', flush=True)

    report = {
        'gpu': gpu_name,
        'load_s': round(load_s, 2),
        'prompt_tokens': len(prompt_ids),
        'max_new': int(args.max_new),
        'block_size': block_size,
        'sampling': {'temperature': prm.temperature, 'top_p': prm.top_p, 'top_k': prm.top_k, 'seed': prm.seed},
        'strata_target_tps': STRATA_TARGET_TPS,
    }

    plain_runs, plain_ids = [], None
    if args.mode in ('plain', 'both'):
        for w in range(int(args.warmup)):
            generate_plain(target, prompt_ids, min(32, int(args.max_new)), sampler=sampler, stop_ids=eos_ids)
        for r in range(int(args.runs)):
            ids, st = generate_plain(target, prompt_ids, int(args.max_new), sampler=sampler, stop_ids=eos_ids)
            plain_runs.append(st)
            if plain_ids is None:
                plain_ids = ids
            print(f'  [plain run {r + 1}/{args.runs}] {st["emitted"]} tok in {st["decode_s"]:.3f}s = '
                  f'{st["tok_per_s"]:.1f} tok/s (prefill {st["prefill_s"] * 1e3:.1f} ms)', flush=True)
        tps = [x['tok_per_s'] for x in plain_runs]
        report['plain'] = {'median_tps': round(statistics.median(tps), 2), 'runs': plain_runs}

    spec_runs, spec_ids = [], None
    if args.mode in ('dflash', 'both'):
        sess = MuseGlimmerDFlashSession(target, df, k=k_draft, sampler=sampler)
        for w in range(int(args.warmup)):
            sess.generate(prompt_ids, min(32, int(args.max_new)), stop_ids=eos_ids)
        for r in range(int(args.runs)):
            ids, st = sess.generate(prompt_ids, int(args.max_new), stop_ids=eos_ids)
            spec_runs.append(st)
            if spec_ids is None:
                spec_ids = ids
            print(f'  [dflash run {r + 1}/{args.runs}] {st["emitted"]} tok in {st["decode_s"]:.3f}s = '
                  f'{st["tok_per_s"]:.1f} tok/s | accept={st["mean_tokens_per_round"]:.2f} tok/round '
                  f'({st["acceptance_rate"] * 100:.1f}% drafts) | vs Strata {STRATA_TARGET_TPS}: '
                  f'{st["tok_per_s"] / STRATA_TARGET_TPS * 100:.1f}%', flush=True)
        tps = [x['tok_per_s'] for x in spec_runs]
        report['dflash'] = {
            'median_tps': round(statistics.median(tps), 2),
            'mean_tokens_per_round': round(statistics.mean(x['mean_tokens_per_round'] for x in spec_runs), 3),
            'pct_of_strata_target': round(statistics.median(tps) / STRATA_TARGET_TPS * 100.0, 1),
            'runs': spec_runs,
        }
        if plain_ids is not None and spec_ids is not None:
            exact = (plain_ids == spec_ids)
            report['exact_match'] = exact
            print(f'  [parity] plain vs dflash token-for-token exact: {exact} ({len(spec_ids)} tok)', flush=True)
            if args.verify_exact and not exact:
                raise AssertionError(f'Exact parity failed at first diff')

    if args.mode == 'http':
        dr = MuseGlimmerDFlashDrafter(df) if df is not None else None
        set_model_alias('muse-glimmer-30b', thinking=True, effort=True,
                        effort_levels=('low', 'medium', 'high', 'xhigh'), default_effort=args.reasoning_effort)
        sess = MuseGlimmerServeSession(target, drafter=dr, eos_ids=eos_ids)
        srv = K3Server(sess, tok, port=0, builder=PromptBuilder.from_tokenizer(tok), proc_name=None,
                       drafter=dr, sampling=prm, model_path=args.model, model_alias='muse-glimmer-30b',
                       parser_format='muse_glimmer').start()
        try:
            for _ in range(int(args.warmup)):
                _run_http_bench(srv, 'muse-glimmer-30b', msgs, argparse.Namespace(**dict(vars(args), max_new=32)))
            http_runs = []
            for r in range(int(args.runs)):
                hr = _run_http_bench(srv, 'muse-glimmer-30b', msgs, args)
                http_runs.append(hr)
                print(f'  [http SSE run {r + 1}/{args.runs}] ttft={hr["ttft_ms"]:.1f} ms | '
                      f'decode={hr["decode_tps"]:.1f} tok/s | reasoning={hr["reasoning_chars"]}ch '
                      f'content={hr["content_chars"]}ch tools={hr["tool_calls"]} leaks={len(hr["leaked_tags"])}', flush=True)
            report['http'] = http_runs
        finally:
            srv.stop()

    if args.json:
        print(json.dumps(report, indent=2), flush=True)
    print('RESULT PASS', flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default=os.environ.get('CAMINUS_MUSE_GLIMMER_DIR', ''),
                    help='Muse-Glimmer-1.5-30B-INT4 HuggingFace directory')
    ap.add_argument('--dflash', '--drafter', dest='dflash',
                    default=os.environ.get('CAMINUS_MUSE_GLIMMER_ASSISTANT_DIR', ''),
                    help='Muse-Glimmer-1.5-30B-INT4-assistant DFlash-2 directory')
    ap.add_argument('--mode', choices=('plain', 'dflash', 'both', 'http'), default='both',
                    help='benchmark mode (default: both)')
    ap.add_argument('--temperature', type=float, default=1.0, help='sampling temperature (default: 1.0)')
    ap.add_argument('--top-p', type=float, default=0.95, help='nucleus top_p (default: 0.95)')
    ap.add_argument('--top-k', type=int, default=64, help='top_k cutoff (default: 64)')
    ap.add_argument('--min-p', type=float, default=0.0, help='min_p cutoff (default: 0.0)')
    ap.add_argument('--seed', type=int, default=42, help='Philox seed (default: 42)')
    ap.add_argument('--block-size', type=int, default=8, help='DFlash-2 block size 2..16 (default: 8 -> k=7; toggle 16 -> k=15)')
    ap.add_argument('--max-new', type=int, default=256, help='max generated tokens per run (default: 256)')
    ap.add_argument('--max-ctx', type=int, default=4096, help='engine context length (default: 4096)')
    ap.add_argument('--warmup', type=int, default=1, help='warmup runs (default: 1)')
    ap.add_argument('--runs', type=int, default=3, help='timed runs (default: 3)')
    ap.add_argument('--reasoning-effort', choices=('low', 'medium', 'high', 'xhigh'), default='xhigh',
                    help='chat template reasoning_effort (default: xhigh)')
    ap.add_argument('--prompt', default=DEFAULT_USER_PROMPT, help='user prompt text')
    ap.add_argument('--verify-exact', action='store_true',
                    help='assert plain and DFlash-2 token sequences match token-for-token')
    ap.add_argument('--cpu-smoke', action='store_true', help='0-GPU CI validation on synthetic target + assistant + mock HTTP')
    ap.add_argument('--json', action='store_true', help='print JSON summary report')
    args = ap.parse_args(argv)

    if args.cpu_smoke:
        os.environ['HIP_VISIBLE_DEVICES'] = ''
        return run_cpu_smoke(args)

    rc = run_gpu_bench(args)
    if sys.platform == 'win32':
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    return rc


if __name__ == '__main__':
    sys.exit(main())
