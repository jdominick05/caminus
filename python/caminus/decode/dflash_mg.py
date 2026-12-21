"""Speculative decoding adapter and session for Muse-Glimmer-1.5-30B-INT4 + official DFlash-2 drafter
(engine/muse_glimmer.py + engine/muse_glimmer_dflash.py).

Two layers:
  1. MuseGlimmerDFlashDrafter: host-accept drafter adapter matching decode/dflash35.py (Dflash35Drafter)
     for K3Session / PromptCache integration (interval + RingSlots checks, filler fallback, window
     export/import across RING=4096 wrap).
  2. MuseGlimmerDFlashSession: end-to-end speculative decoding loop that prefills a prompt, drafts k
     tokens [anchor, MASK x k], verifies [anchor, draft_0 .. draft_{k-1}] in one parallel target
     verify_t pass, accepts the longest greedy-matched prefix + bonus token, rewinds target SWA+Global
     KV cleanly via target.set_pos(), and injects ONLY accepted target taps into the drafter ring.
     Works identically with GPU engines (MuseGlimmerEngine + MuseGlimmerDFlash) and CPU reference
     oracles (MuseGlimmerRef + MuseGlimmerDFlashRef).
"""
import contextlib
import time

import numpy as np
import torch

from ..decode.dflash import RingSlots, StaleRingError
from ..engine.muse_glimmer_dflash import RING, MuseGlimmerDFlash
from ..serve import candsample as CS
from ..serve.engine import EngineSession, PrefillStats
from ..serve.sampler import Sampler, SamplingParams


class MuseGlimmerDFlashDrafter:
    """MuseGlimmerDFlash wrapped with the K3Session / PromptCache host-accept drafter interface."""
    kind = 'dflash_mg'
    spec_type = 'draft-dflash'
    device_accept = False

    def __init__(self, d, k=None):
        if not hasattr(d, 'draft') or not hasattr(d, 'inject_taps') or not (
            hasattr(d, 'ring_tags') or hasattr(d, 'injected_tags')
        ):
            raise ValueError(f'MuseGlimmerDFlashDrafter: {type(d).__name__} is not a MuseGlimmerDFlash drafter')
        self.d = d
        self._k_cap = None if k is None else int(k)
        self.df = self
        self.tgt = getattr(d, 'eng', None)
        self.queued = None
        self.lo = 0
        self.hi = 0
        self.filler = False
        self.stats = dict(rounds=0, filler=0, injected=0)

    # Engine-level properties read by PromptCache Layout / engine_key
    path = property(lambda s: getattr(s.d, 'path', ''))
    window = property(lambda s: int(getattr(s.d, 'window', getattr(s.d, 'W', 4096))))
    ring = property(lambda s: int(getattr(s.d, 'ring', getattr(s.d, 'ring_size', RING))))
    nl = property(lambda s: s.d.nl)
    nkv = property(lambda s: s.d.nkv)
    hd = property(lambda s: s.d.hd)
    row_bytes = property(lambda s: getattr(s.d, 'row_bytes', 0))
    dx = property(lambda s: getattr(s.d, 'dx', 0))
    T = property(lambda s: min(int(getattr(s.d, 'T', getattr(s.d, 'block_size', 8))), s._k_cap + 1)
                 if s._k_cap is not None else int(getattr(s.d, 'T', getattr(s.d, 'block_size', 8))))
    k = property(lambda s: s.T - 1)
    layers_tgt = property(lambda s: tuple(getattr(s.d, 'layers_tgt', ())))
    mib = property(lambda s: getattr(s.d, 'mib', 0.0))
    token = property(lambda s: int(getattr(s.d, 'token', getattr(s.d, 'mask_id', 0))))
    ring_tags = property(lambda s: getattr(s.d, 'ring_tags', None))

    def draft(self, last, n0, k=None):
        """Delegate directly to the underlying drafter (keeps adapter usable in MuseGlimmerDFlashSession)."""
        k_run = self.k if k is None else min(int(k), self.k)
        out = self.d.draft(int(last), int(n0), k=k_run)
        if isinstance(out, tuple):
            out = out[0]
        return [int(x) for x in out]

    # -- Feeding target features -------------------------------------------------------------------

    def _record_interval(self, i0, n):
        if i0 > self.hi or i0 < self.lo:
            self.lo = i0
        self.hi = i0 + n
        self.stats['injected'] += n

    def _as_backend(self, arr):
        if not hasattr(self.d, 'ring_tags') and isinstance(arr, torch.Tensor):
            return arr.detach().float().cpu().numpy()
        return arr

    def inject_taps(self, i0, tap_buf):
        """Inject native target tap_buf [n, n_target_layers, D] at positions i0 .. i0 + n - 1."""
        if tap_buf is None:
            return
        i0, n = int(i0), int(tap_buf.shape[0])
        if n <= 0:
            return
        self.d.inject_taps(i0, self._as_backend(tap_buf))
        self._record_interval(i0, n)

    def inject(self, i0, feats):
        """Inject target features [n_target_layers, n, D] (Dflash35 / RefDFlash layout) OR native [n, n_target_layers, D]."""
        if feats is None:
            return
        nt = len(self.d.layers_tgt)
        if feats.ndim == 3 and (
            (feats.shape[1] == nt and feats.shape[0] != nt)
            or (feats.shape[1] == nt and self.tgt is not None and feats is getattr(self.tgt, 'tap_buf', None))
        ):
            self.inject_taps(i0, feats)
            return
        i0, n = int(i0), int(feats.shape[1])
        if n <= 0:
            return
        self.d.inject(i0, self._as_backend(feats))
        self._record_interval(i0, n)

    def _inject_raw_tensor(self, pos0, n, t, layout):
        nl = len(self.d.layers_tgt)
        if t.ndim != 3:
            raise ValueError(f'MuseGlimmerDFlashDrafter: expected 3D tensor, got shape {tuple(t.shape)}')
        if layout == 'taps':
            self.inject_taps(pos0, t[:n])
            return
        if layout == 'features':
            self.inject(pos0, t[:, :n])
            return
        if layout is not None:
            raise ValueError(f'MuseGlimmerDFlashDrafter: unknown layout {layout!r} (expected "taps", "features", or None)')
        is_taps = (t.shape[1] == nl and t.shape[0] >= n)
        is_feats = (t.shape[0] == nl and t.shape[1] >= n)
        if is_taps and is_feats:
            raise ValueError(
                f'MuseGlimmerDFlashDrafter: ambiguous tensor shape {tuple(t.shape)} for n={n}, '
                f'n_layers={nl}; pass layout="taps" or layout="features"'
            )
        if is_taps:
            self.inject_taps(pos0, t[:n])
        elif is_feats:
            self.inject(pos0, t[:, :n])
        else:
            raise ValueError(
                f'MuseGlimmerDFlashDrafter: tensor shape {tuple(t.shape)} does not match '
                f'n={n}, n_layers={nl}'
            )

    def take_pass(self, i0, n, toks, src, layout=None):
        """Session/cache hook after a verify pass on target `src`."""
        n = int(n)
        if n <= 0:
            return
        taps = getattr(src, 'tap_buf', None)
        if taps is not None:
            self.inject_taps(i0, taps[:n])
            return
        feats = getattr(src, 'features', None)
        if feats is not None:
            if layout == 'taps':
                self.inject_taps(i0, feats[:n])
            elif layout == 'features':
                self.inject(i0, feats[:, :n])
            else:
                self._inject_raw_tensor(i0, n, feats, None)

    def fill_chunk(self, h, toks, p0):
        """MTP hook (no-op for DFlash-2, which consumes layer taps via inject_chunk/inject_taps)."""

    def inject_chunk(self, src, a, n, layout=None):
        """Prefill per-chunk hook for positions a .. a + n - 1."""
        a, n = int(a), int(n)
        if n <= 0:
            return
        if isinstance(src, torch.Tensor):
            self._inject_raw_tensor(a, n, src, layout)
            return
        taps = getattr(src, 'tap_buf', None)
        if taps is not None:
            self.inject_taps(a, taps[:n])
            return
        feats = getattr(src, 'features', None)
        if feats is not None:
            if layout == 'taps':
                self.inject_taps(a, feats[:n])
            elif layout == 'features':
                self.inject(a, feats[:, :n])
            else:
                self._inject_raw_tensor(a, n, feats, None)

    def prefill(self, toks, n_h):
        """All passes and prefill chunks already injected their features."""

    # -- PromptCache bookkeeping -------------------------------------------------------------------

    def injected_to(self):
        return int(self.hi)

    def skip_inject(self, p):
        p = int(p)
        if p > self.hi:
            self.lo = self.hi = p

    def followed(self):
        return True

    def drop_stale(self):
        return None

    def drop_pending(self):
        return None

    def give_up(self, lo, hi):
        self.hi = min(self.hi, int(lo))
        self.lo = min(self.lo, self.hi)

    def flush(self):
        return None

    def reset(self):
        self.lo = self.hi = 0
        self.filler = False
        self.d.reset()

    def snapshot(self):
        return dict(lo=int(self.lo), hi=int(self.hi), ring_snap=self.d.snapshot())

    def restore(self, s):
        if 'ring_snap' in s:
            self.d.restore(s['ring_snap'])
        self.lo = int(s['lo'])
        self.hi = int(s['hi'])
        self.filler = False

    # -- Session draft call ------------------------------------------------------------------------

    def _covered(self, n0, T_d):
        win_lo = max(0, n0 - (self.window - 1))
        if self.hi < n0 or self.lo > win_lo:
            return False
        if win_lo < n0:
            rt = getattr(self.d, 'ring_tags', None)
            if rt is not None:
                if rt.bad(win_lo, n0) is not None:
                    return False
            else:
                tags = self.d.injected_tags
                mask = self.d.ring_mask
                for p in range(win_lo, n0):
                    if int(tags[p & mask]) != p:
                        return False
        return True

    def __call__(self, toks, k):
        """Draft k tokens after toks[-1] at position n0 = len(toks) - 1, or filler if window uncovered."""
        toks = [int(t) for t in toks]
        n0, k = len(toks) - 1, int(k)
        self.filler = False
        if k <= 0:
            return []
        k_run = min(k, self.T - 1)
        T_d = k_run + 1
        if self.hi > n0:
            self.hi = n0
        self.lo = min(self.lo, self.hi)
        max_pos = int(getattr(self.d, 'max_pos', 1 << 30))
        if n0 < 0 or not self._covered(n0, T_d) or n0 + T_d > max_pos:
            self.filler = True
            self.stats['filler'] += 1
            return [toks[-1]] * k
        self.stats['rounds'] += 1
        out = self.draft(toks[-1], n0, k=k_run)
        if len(out) < k:
            out.extend([out[-1]] * (k - len(out)))
        return out

    # -- PromptCache window export / import --------------------------------------------------------

    def _on(self):
        return torch.cuda.device(self.d.dx) if self.d.L[0]['ring'].is_cuda else contextlib.nullcontext()

    def wrows(self):
        return int(self.d.window) + int(self.d.T)

    def window_state(self, lo):
        hi = int(self.hi)
        lo = min(max(int(lo), int(self.lo), hi - self.wrows()), hi)
        return dict(lo=lo, hi=hi)

    def _rows(self, lo, hi):
        dev = self.d.L[0]['ring'].device
        return torch.arange(lo, hi, device=dev) & (self.ring - 1)

    def export_window(self, win, dm):
        lo, hi = int(dm['lo']), int(dm['hi'])
        if hi <= lo:
            return
        if hi - lo > win.shape[1]:
            raise ValueError(f'MuseGlimmerDFlashDrafter export_window: {hi - lo} rows past slot window {win.shape[1]}')
        with self._on():
            idx = self._rows(lo, hi)
            for il, L in enumerate(self.d.L):
                src = L['ring'].view(torch.uint8).view(self.ring, self.d.row_bytes)
                torch.index_select(src, 0, idx, out=win[il, :hi - lo])

    def import_window(self, win, dm):
        if dm is None:
            return
        lo, hi = int(dm['lo']), int(dm['hi'])
        if hi <= lo:
            return
        with self._on():
            idx = self._rows(lo, hi)
            for il, L in enumerate(self.d.L):
                L['ring'].view(torch.uint8).view(self.ring, self.d.row_bytes).index_copy_(0, idx, win[il, :hi - lo])

    def set_window_state(self, dm):
        self.d.ring_tags.reset()
        if dm is None:
            self.lo = self.hi = 0
        else:
            self.lo, self.hi = int(dm['lo']), int(dm['hi'])
            if self.hi > self.lo:
                self.d.ring_tags.set(max(self.lo, self.hi - self.ring), self.hi, True)


# -- End-to-end speculative decoding session (GPU MuseGlimmerEngine OR CPU MuseGlimmerRef) ---------

def _is_gpu_target(target):
    return hasattr(target, 'verify_t')


class _DeviceCandSampler:
    """Fast device-assisted candidate sampler for single-card MuseGlimmerEngine logits [T, V].

    Splits [T, V] into two equal halves, runs caminus.device.topk.Candidates on GPU for top-k'
    candidates (k' <= 176), copies only ~14 KB to pinned host memory, and executes bitwise-exact
    caminus.serve.candsample.sample_and_match_batched / sample_and_match (falling back to a full
    row copy only on a rare tie at the cut or top_k > 64 / top_k == 0).
    """

    def __init__(self, target, max_T=16):
        from ..device import topk
        self.dev = int(target.dev)
        self.dev_t = torch.device('cuda', self.dev)
        self.V = int(target.vocab)
        self.vh = int(getattr(target, 'vh', self.V // 2))
        self.max_T = int(max_T)
        self.kmax = CS.MAX_TOP_K + 64 + 2 * self.max_T + CS.TIE_MARGIN + 8
        with torch.cuda.device(self.dev_t):
            self._cand = [
                topk.Candidates(self.dev_t, self.max_T, self.kmax, cols=self.vh),
                topk.Candidates(self.dev_t, self.max_T, self.kmax, cols=self.V - self.vh),
            ]
        self._h_val = [torch.zeros(self.max_T, self.kmax, dtype=torch.float32, pin_memory=True) for _ in (0, 1)]
        self._h_idx = [torch.zeros(self.max_T, self.kmax, dtype=torch.int64, pin_memory=True) for _ in (0, 1)]
        self._h_pen = [torch.zeros(self.max_T, self.kmax, dtype=torch.float32, pin_memory=True) for _ in (0, 1)]
        self._ev = [None, None]

    def _run_halves(self, lg_rows, pid, kp):
        R = int(lg_rows.shape[0])
        halves = (lg_rows[:, :self.vh], lg_rows[:, self.vh:])
        with torch.cuda.device(self.dev_t):
            for c in (0, 1):
                lo, hi = (0, self.vh) if c == 0 else (self.vh, self.V)
                sel = pid[(pid >= lo) & (pid < hi)]
                cand = self._cand[c]
                cand.run(halves[c], kp, sel - lo)
                self._h_val[c][:R].copy_(cand.val[:R], non_blocking=True)
                self._h_idx[c][:R].copy_(cand.idx[:R], non_blocking=True)
                if len(sel):
                    self._h_pen[c][:R].copy_(cand.pen[:R], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                self._ev[c] = ev

    def sample_and_match(self, lg_rows, drafts, sampler, history, stop_ids=()):
        """Sample rows[0..len(drafts)] and match against drafts with bitwise candsample exactness."""
        prm = sampler.params
        R = len(drafts) + 1
        pid = CS.penalty_ids(prm, history, drafts)
        kp = CS.k_prime(prm, len(pid))
        if kp is not None and kp > self.kmax:
            kp = None

        def fetch(j):
            with torch.cuda.device(self.dev_t):
                return lg_rows[j].float().cpu().numpy()

        if kp is None:
            rows = [CS.Row() for _ in range(R)]
            return CS.sample_and_match(rows, sampler, list(drafts), history, stop_ids, fetch=fetch)

        self._run_halves(lg_rows[:R], pid, kp)
        kk = min(kp, self.vh, self.V - self.vh)
        if CS.batched_ok(prm):
            base = len(history)
            us = [sampler.uniform(base + j) for j in range(R)]
            for c in (0, 1):
                self._ev[c].synchronize()
            V0 = self._h_val[0][:R, :kk].numpy()
            I0 = self._h_idx[0][:R, :kk].numpy()
            V1 = self._h_val[1][:R, :kk].numpy()
            I1 = self._h_idx[1][:R, :kk].numpy() + self.vh
            return CS.sample_and_match_batched(V0, I0, V1, I1, sampler, list(drafts), history, stop_ids, fetch=fetch, us=us)

        for c in (0, 1):
            self._ev[c].synchronize()
        n0 = int((pid < self.vh).sum())
        rows = []
        for j in range(R):
            c0 = (self._h_val[0][j, :kk].numpy().copy(), self._h_idx[0][j, :kk].numpy().copy())
            c1 = (self._h_val[1][j, :kk].numpy().copy(), self._h_idx[1][j, :kk].numpy() + self.vh)
            pv = (np.concatenate((self._h_pen[0][j, :n0].numpy(), self._h_pen[1][j, :len(pid) - n0].numpy()))
                  if len(pid) else np.zeros(0, np.float32))
            rows.append(CS.Row(cards=[c0, c1], pid=pid, pvals=pv))
        return CS.sample_and_match(rows, sampler, list(drafts), history, stop_ids, fetch=fetch)

    def sample_one(self, lg_row, sampler, history):
        return self.sample_and_match(lg_row.view(1, -1), [], sampler, history)[0]


def _target_verify(target, token_ids, pos0, tap_layers, want_argmax=True):
    """Run T-token verify on either MuseGlimmerEngine (GPU) or MuseGlimmerRef (CPU).

    When want_argmax=True: returns (greedy_ids [T] list[int], tap_buf [T, n_taps, D]).
    When want_argmax=False: returns (logits [T, V] Tensor or ndarray, tap_buf [T, n_taps, D]).
    """
    if _is_gpu_target(target):
        out, taps = target.verify_t(token_ids, pos0=pos0, commit=0, want_argmax=want_argmax)
        if want_argmax:
            return [int(x) for x in out], taps
        return out, taps
    logits, taps = target.forward(token_ids, tap_layers=tap_layers, return_taps=True, pos0=pos0)
    if want_argmax:
        return [int(x) for x in np.argmax(logits, axis=-1)], taps
    return logits, taps


def _drafter_inject_taps(drafter, pos0, taps):
    if hasattr(drafter, 'inject_taps'):
        drafter.inject_taps(pos0, taps)
    else:
        arr = taps.permute(1, 0, 2).contiguous() if isinstance(taps, torch.Tensor) else np.asarray(taps).transpose(1, 0, 2)
        drafter.inject(pos0, arr)


def _drafter_draft(drafter, last, n0, k):
    res = drafter.draft(int(last), int(n0), k=int(k))
    # MuseGlimmerDFlashRef.draft returns (drafts, logits, picks); MuseGlimmerDFlash.draft returns drafts
    if isinstance(res, tuple):
        return [int(x) for x in res[0]]
    return [int(x) for x in res]


def _is_plain_greedy(sampler):
    return sampler is None or (sampler.params.greedy and not sampler.params.penalties_on)


class MuseGlimmerDFlashSession:
    """Exact speculative decoding session coupling Muse-Glimmer target + official DFlash-2 drafter.

    Supports BOTH greedy decoding (sampler=None or temperature=0) AND non-greedy sampling
    (e.g. Muse-Glimmer defaults temperature=1.0, top_p=0.95, top_k=64 via Philox-seeded
    Sampler / device-assisted candsample) with exact token-for-token equivalence to plain T=1 decode!

    Protocol per speculative round at position n0 with anchor token `last`:
      1. Drafter drafts k tokens [d_0, ..., d_{k-1}] for positions [n0+1 .. n0+k] using injected context < n0.
      2. Target verifies [last, d_0, ..., d_{k-1}] in a single T = k+1 pass at pos0 = n0, yielding
         target logits/argmax and target taps [t_0, ..., t_k].
      3. Greedy: find longest prefix j where d_i == argmax_i; bonus = argmax_j.
         Sampled: sample_and_match with Philox(seed, pos) over rows 0..k against drafts.
      4. Emit accepted prefix + bonus (or truncated at stop_ids).
      5. Rewind target SWA + Global KV cleanly via target.set_pos(n0 + n_acc_pos).
      6. Inject ONLY accepted target taps t[0 : n_acc_pos] at positions n0 .. n0 + n_acc_pos - 1 into drafter ring.
      7. Advance n0 <- n0 + n_acc_pos, anchor <- emitted[-1].
    """

    def __init__(self, target, drafter, k=None, sampler=None, sampling_params=None):
        self.target = target
        self.drafter = drafter
        if sampler is not None and sampling_params is not None:
            raise ValueError('MuseGlimmerDFlashSession: pass sampler or sampling_params, not both')
        self.sampler = sampler if sampler is not None else (
            Sampler(sampling_params) if sampling_params is not None else None
        )
        self._dev_sampler = None
        self.layers_tgt = tuple(getattr(drafter, 'layers_tgt', getattr(target, 'tap_layers', (1, 13, 25, 37, 49))))
        max_k = int(getattr(drafter, 'k', getattr(drafter, 'block_size', 16) - 1))
        self.k = max_k if k is None else int(k)
        if not 1 <= self.k <= max_k:
            raise ValueError(f'MuseGlimmerDFlashSession: k={self.k} outside 1..{max_k}')
        self.max_ctx = int(getattr(target, 'max_ctx', 4096))
        self.pos = 0
        self.anchor = None
        self.history = []
        self.reset_stats()

    def _get_dev_sampler(self):
        if self._dev_sampler is None and _is_gpu_target(self.target):
            self._dev_sampler = _DeviceCandSampler(self.target, max_T=self.k + 1)
        return self._dev_sampler

    def reset_stats(self):
        self.stats = dict(
            rounds=0,
            drafted=0,
            accepted=0,
            emitted=0,
            fallback_t1=0,
            prefill_tokens=0,
            prefill_s=0.0,
            decode_s=0.0,
        )

    def reset(self):
        self.target.reset()
        self.drafter.reset()
        self.pos = 0
        self.anchor = None
        self.history = []
        self.reset_stats()

    def prefill(self, prompt_ids, chunk=16, sampler=None):
        """Prefill prompt_ids through target in chunks up to `chunk`, injecting all target taps into drafter.

        Returns the first generated token (which becomes the anchor for position len(prompt_ids)).
        """
        ids = [int(x) for x in prompt_ids]
        if not ids:
            raise ValueError('MuseGlimmerDFlashSession.prefill: prompt_ids must be non-empty')
        if len(ids) >= self.max_ctx:
            raise ValueError(f'MuseGlimmerDFlashSession.prefill: prompt len {len(ids)} >= max_ctx {self.max_ctx}')

        smp = self.sampler if sampler is None else sampler
        greedy = _is_plain_greedy(smp)
        self.reset()
        t0 = time.perf_counter()
        chunk = max(1, min(int(chunk), 16))
        p = 0
        last_tok = None
        while p < len(ids):
            step = min(chunk, len(ids) - p)
            is_last = (p + step >= len(ids))
            want_arg = greedy or (not is_last)
            out, taps = _target_verify(self.target, ids[p:p + step], p, self.layers_tgt, want_argmax=want_arg)
            _drafter_inject_taps(self.drafter, p, taps[:step])
            if is_last:
                if greedy:
                    last_tok = int(out[-1])
                elif _is_gpu_target(self.target):
                    last_tok = self._get_dev_sampler().sample_one(out[step - 1], smp, ids)
                else:
                    last_tok = smp.sample(out[step - 1], ids)
            p += step
        self.pos = len(ids)
        self.anchor = last_tok
        self.history = list(ids) + [last_tok]
        self.stats['prefill_tokens'] = len(ids)
        self.stats['prefill_s'] = time.perf_counter() - t0
        return last_tok

    def step_speculative(self, k=None, stop_ids=(), max_emit=None, sampler=None):
        """Run one speculative verify round starting at self.pos with self.anchor."""
        if self.anchor is None:
            raise RuntimeError('MuseGlimmerDFlashSession.step_speculative: call prefill() first')
        smp = self.sampler if sampler is None else sampler
        greedy = _is_plain_greedy(smp)
        stop = frozenset(int(x) for x in stop_ids)
        n0 = self.pos
        rem_ctx = self.max_ctx - n0 - 1
        if rem_ctx < 0:
            raise RuntimeError(f'MuseGlimmerDFlashSession: position {n0} reached max_ctx {self.max_ctx}')

        k_want = self.k if k is None else int(k)
        k_run = min(k_want, rem_ctx)
        if max_emit is not None:
            k_run = min(k_run, max(0, int(max_emit) - 1))

        if k_run <= 0:
            out, taps = _target_verify(self.target, [self.anchor], n0, self.layers_tgt, want_argmax=greedy)
            if greedy:
                bonus = int(out[0])
            elif _is_gpu_target(self.target):
                bonus = self._get_dev_sampler().sample_one(out[0], smp, self.history)
            else:
                bonus = smp.sample(out[0], self.history)
            _drafter_inject_taps(self.drafter, n0, taps[:1])
            self.pos = n0 + 1
            self.anchor = bonus
            self.history.append(bonus)
            self.stats['fallback_t1'] += 1
            self.stats['emitted'] += 1
            return dict(emitted=[bonus], drafts=[], accepted=0, bonus=bonus, stopped=(bonus in stop))

        drafts = _drafter_draft(self.drafter, self.anchor, n0, k_run)
        verify_seq = [self.anchor] + drafts
        out, taps = _target_verify(self.target, verify_seq, n0, self.layers_tgt, want_argmax=greedy)

        if greedy:
            j = 0
            while j < k_run and out[j] == drafts[j]:
                j += 1
            bonus = int(out[j])
            emitted = drafts[:j] + [bonus]
            acc_drafts = j
            stopped = False
            if stop:
                for idx, tok in enumerate(emitted):
                    if tok in stop:
                        emitted = emitted[:idx + 1]
                        acc_drafts = idx
                        bonus = int(tok)
                        stopped = True
                        break
        else:
            if _is_gpu_target(self.target):
                emitted = self._get_dev_sampler().sample_and_match(out, drafts, smp, self.history, stop_ids=stop)
            else:
                emitted = smp.sample_and_match(out, drafts, self.history, stop_ids=stop)
            stopped = bool(stop and emitted and emitted[-1] in stop)
            bonus = int(emitted[-1])
            acc_drafts = len(emitted) - 1

        n_acc_pos = len(emitted)
        # Rewind target SWA + Global KV cleanly to n0 + n_acc_pos and inject ONLY accepted target taps!
        self.target.set_pos(n0 + n_acc_pos)
        _drafter_inject_taps(self.drafter, n0, taps[:n_acc_pos])

        self.pos = n0 + n_acc_pos
        self.anchor = int(emitted[-1])
        self.history.extend(emitted)
        self.stats['rounds'] += 1
        self.stats['drafted'] += k_run
        self.stats['accepted'] += acc_drafts
        self.stats['emitted'] += len(emitted)

        return dict(emitted=emitted, drafts=drafts, accepted=acc_drafts, bonus=bonus, stopped=stopped)

    def generate(self, prompt_ids, max_new_tokens, stop_ids=(), k=None, prefill_chunk=16, sampler=None):
        """Prefill + speculative decode up to max_new_tokens. Returns (generated_ids, summary_stats)."""
        smp = self.sampler if sampler is None else sampler
        max_new = int(max_new_tokens)
        if max_new <= 0:
            self.prefill(prompt_ids, chunk=prefill_chunk, sampler=smp)
            return [], self.summary()
        stop = frozenset(int(x) for x in stop_ids)
        first = self.prefill(prompt_ids, chunk=prefill_chunk, sampler=smp)
        out = [first]
        if first in stop or len(out) >= max_new:
            return out, self.summary()

        t0 = time.perf_counter()
        while len(out) < max_new:
            rem = max_new - len(out)
            res = self.step_speculative(k=k, stop_ids=stop, max_emit=rem, sampler=smp)
            out.extend(res['emitted'])
            if res['stopped']:
                break
        self.stats['decode_s'] = time.perf_counter() - t0
        return out[:max_new], self.summary()

    def summary(self):
        st = dict(self.stats)
        rounds = st['rounds']
        st['mean_accepted_drafts'] = (st['accepted'] / rounds) if rounds else 0.0
        st['mean_tokens_per_round'] = ((st['accepted'] + rounds) / rounds) if rounds else 0.0
        st['acceptance_rate'] = (st['accepted'] / st['drafted']) if st['drafted'] else 0.0
        st['tok_per_s'] = (st['emitted'] / st['decode_s']) if st['decode_s'] > 0 else 0.0
        return st


def generate_plain(target, prompt_ids, max_new_tokens, sampler=None, stop_ids=(), prefill_chunk=16):
    """Plain T=1 decode baseline on MuseGlimmerEngine (GPU) or MuseGlimmerRef (CPU) with optional Sampler.

    Produces the exact reference token sequence (greedy or Philox-seeded sampled) that
    MuseGlimmerDFlashSession matches token-for-token.
    """
    ids = [int(x) for x in prompt_ids]
    max_new = int(max_new_tokens)
    stop = frozenset(int(x) for x in stop_ids)
    greedy = _is_plain_greedy(sampler)
    dev_smp = None if (greedy or not _is_gpu_target(target)) else _DeviceCandSampler(target, max_T=1)
    target.reset()
    t0 = time.perf_counter()
    chunk = max(1, min(int(prefill_chunk), 16))
    p = 0
    first = None
    while p < len(ids):
        step = min(chunk, len(ids) - p)
        is_last = (p + step >= len(ids))
        want_arg = greedy or (not is_last)
        out, _ = _target_verify(target, ids[p:p + step], p, (), want_argmax=want_arg)
        if is_last:
            if greedy:
                first = int(out[-1])
            elif _is_gpu_target(target):
                first = dev_smp.sample_one(out[step - 1], sampler, ids)
            else:
                first = sampler.sample(out[step - 1], ids)
        p += step
    prefill_s = time.perf_counter() - t0
    if max_new <= 0:
        return [], dict(prefill_tokens=len(ids), prefill_s=prefill_s, decode_s=0.0, emitted=0, tok_per_s=0.0)
    gen = [first]
    hist = list(ids) + [first]
    pos = len(ids)
    if first in stop or len(gen) >= max_new:
        return gen, dict(prefill_tokens=len(ids), prefill_s=prefill_s, decode_s=0.0, emitted=len(gen), tok_per_s=0.0)
    t_dec = time.perf_counter()
    while len(gen) < max_new:
        out, _ = _target_verify(target, [gen[-1]], pos, (), want_argmax=greedy)
        if greedy:
            nxt = int(out[0])
        elif _is_gpu_target(target):
            nxt = dev_smp.sample_one(out[0], sampler, hist)
        else:
            nxt = sampler.sample(out[0], hist)
        pos += 1
        gen.append(nxt)
        hist.append(nxt)
        if nxt in stop:
            break
    decode_s = time.perf_counter() - t_dec
    emitted_dec = len(gen) - 1
    return gen, dict(
        prefill_tokens=len(ids),
        prefill_s=prefill_s,
        decode_s=decode_s,
        emitted=emitted_dec,
        tok_per_s=(emitted_dec / decode_s) if decode_s > 0 else 0.0,
    )


class MuseGlimmerServeSession(EngineSession):
    """Lightweight EngineSession wrapping MuseGlimmerEngine (or MuseGlimmerRef) + optional MuseGlimmerDFlashDrafter.

    Implements the complete caminus.serve.engine.EngineSession contract without requiring POSIX PromptCache,
    supporting prefix reuse across consecutive turns, greedy & non-greedy sampling (via _DeviceCandSampler /
    candsample on GPU or Sampler on CPU), and DFlash-2 k<=15 speculative verification.
    """

    def __init__(self, target, drafter=None, eos_ids=(200001, 200008), prefill_chunk=16, stats=None, block_size=8):
        self.target = target
        self.dr = drafter
        self.drafter = drafter
        self.ntok = int(getattr(drafter, 'T', block_size)) if drafter is not None else 1
        self.max_ctx = int(getattr(target, 'max_ctx', 4096)) - max(0, self.ntok - 2)
        self.n_vocab = int(getattr(target, 'vocab', getattr(target, 'vocab_size', 202048)))
        self.eos_ids = tuple(int(x) for x in eos_ids)
        self.prefill_chunk = max(1, min(int(prefill_chunk), 16))
        self.stats = stats
        self.last_prefill = PrefillStats()
        self.layers_tgt = tuple(getattr(drafter.d, 'layers_tgt', ()) if drafter is not None and hasattr(drafter, 'd')
                                else getattr(target, 'tap_layers', (1, 13, 25, 37, 49)))
        self._dev_sampler = _DeviceCandSampler(target, max_T=max(1, self.ntok)) if _is_gpu_target(target) else None
        self._log = []
        self._pass = None
        self.reset()

    @property
    def tokens(self):
        return tuple(self._log)

    def reset(self):
        self.target.reset()
        if self.dr is not None:
            self.dr.reset()
        self._log = []
        self._pass = None

    def abort(self):
        self._pass = None
        if self._log and hasattr(self.target, 'set_pos'):
            try:
                self.target.set_pos(len(self._log))
            except (ValueError, RuntimeError):
                self.reset()
        else:
            self.reset()

    def _lcp(self, ids):
        n = min(len(self._log), len(ids) - 1)
        i = 0
        while i < n and self._log[i] == ids[i]:
            i += 1
        return i

    def plan(self, ids, max_new=None, hint=None):
        ids = [int(x) for x in ids]
        return self._lcp(ids) if len(ids) > 1 and self._log and len(self._log) <= len(ids) - 1 and self._lcp(ids) == len(self._log) else 0

    def prefill(self, ids, cancel=None, marks=None, max_new=None, hint=None):
        ids = [int(x) for x in ids]
        if not ids:
            raise ValueError('MuseGlimmerServeSession.prefill: empty prompt')
        t0 = time.perf_counter()
        self._pass = None
        cached = self.plan(ids)
        if cached == 0:
            self.reset()
        p = cached
        last_row = None
        passes = 0
        while p < len(ids):
            if cancel is not None and (cancel.is_set() if hasattr(cancel, 'is_set') else cancel()):
                self._log = ids[:p]
                self.last_prefill = PrefillStats(prompt_n=len(ids), cached_n=cached, processed_n=p - cached,
                                                 passes=passes, ms=(time.perf_counter() - t0) * 1e3,
                                                 restore='live' if cached else 'cold', source='live' if cached else 'cold',
                                                 cancelled=True)
                return None
            step = min(self.prefill_chunk, len(ids) - p)
            is_last = (p + step >= len(ids))
            out, taps = _target_verify(self.target, ids[p:p + step], p, self.layers_tgt, want_argmax=False)
            if self.dr is not None and taps is not None:
                self.dr.inject_taps(p, taps[:step])
            if is_last:
                last_row = out[step - 1].float().cpu().numpy() if isinstance(out, torch.Tensor) else np.asarray(out[step - 1], dtype=np.float32)
            p += step
            passes += 1
        self._log = list(ids)
        self.last_prefill = PrefillStats(prompt_n=len(ids), cached_n=cached, processed_n=len(ids) - cached,
                                         passes=passes, ms=(time.perf_counter() - t0) * 1e3,
                                         restore='live' if cached else 'cold', source='live' if cached else 'cold',
                                         lcp=cached)
        return last_row

    def verify(self, feed):
        feed = [int(x) for x in feed]
        i0 = len(self._log)
        _, taps = _target_verify(self.target, feed, i0, self.layers_tgt, want_argmax=False)
        self._pass = dict(i0=i0, seq=feed, taps=taps)
        return None

    def sample_pass(self, feed, drafts, sampler, history, stop_ids=()):
        feed = [int(x) for x in feed]
        drafts = [int(x) for x in drafts]
        F, k = len(feed), len(drafts)
        i0 = len(self._log)
        seq = feed + drafts
        greedy = _is_plain_greedy(sampler)
        stop = frozenset(int(x) for x in stop_ids)
        self.drafts_real = bool(k > 0 and self.dr is not None and not getattr(self.dr, 'filler', False))
        out, taps = _target_verify(self.target, seq, i0, self.layers_tgt, want_argmax=greedy)
        if greedy:
            j = 0
            while j < k and out[F - 1 + j] == drafts[j]:
                j += 1
            emitted = drafts[:j] + [int(out[F - 1 + j])]
            for idx, tok in enumerate(emitted):
                if tok in stop:
                    emitted = emitted[:idx + 1]
                    break
        elif _is_gpu_target(self.target):
            emitted = self._dev_sampler.sample_and_match(out[F - 1:F + k], drafts, sampler, history, stop_ids=stop)
        else:
            emitted = sampler.sample_and_match(out[F - 1:F + k], drafts, history, stop_ids=stop)
        self._pass = dict(i0=i0, seq=seq, taps=taps)
        return emitted

    def accept(self, n):
        p = self._pass
        if p is None:
            raise RuntimeError('MuseGlimmerServeSession.accept without verify/sample_pass')
        i0 = p['i0']
        if hasattr(self.target, 'set_pos'):
            self.target.set_pos(i0 + n)
        if self.dr is not None and p['taps'] is not None and n > 0:
            self.dr.inject_taps(i0, p['taps'][:n])
        self._log.extend(p['seq'][:n])
        self._pass = None

    def end(self):
        if self._pass is not None:
            raise RuntimeError('MuseGlimmerServeSession.end without accept')
