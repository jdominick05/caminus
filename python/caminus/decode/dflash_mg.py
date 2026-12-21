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


class MuseGlimmerDFlashDrafter:
    """MuseGlimmerDFlash wrapped with the K3Session / PromptCache host-accept drafter interface."""
    kind = 'dflash_mg'
    spec_type = 'draft-dflash'
    device_accept = False

    def __init__(self, d):
        if not hasattr(d, 'draft') or not hasattr(d, 'inject_taps') or not hasattr(d, 'ring_tags'):
            raise ValueError(f'MuseGlimmerDFlashDrafter: {type(d).__name__} is not a MuseGlimmerDFlash drafter')
        self.d = d
        self.df = self
        self.tgt = getattr(d, 'eng', None)
        self.queued = None
        self.lo = 0
        self.hi = 0
        self.filler = False
        self.stats = dict(rounds=0, filler=0, injected=0)

    # Engine-level properties read by PromptCache Layout / engine_key
    path = property(lambda s: s.d.path)
    window = property(lambda s: s.d.window)
    ring = property(lambda s: int(s.d.ring))
    nl = property(lambda s: s.d.nl)
    nkv = property(lambda s: s.d.nkv)
    hd = property(lambda s: s.d.hd)
    row_bytes = property(lambda s: s.d.row_bytes)
    dx = property(lambda s: s.d.dx)
    T = property(lambda s: s.d.T)
    k = property(lambda s: int(getattr(s.d, 'k', s.d.T - 1)))
    layers_tgt = property(lambda s: tuple(getattr(s.d, 'layers_tgt', ())))
    mib = property(lambda s: s.d.mib)
    token = property(lambda s: int(s.d.token))
    ring_tags = property(lambda s: s.d.ring_tags)

    def draft(self, last, n0, k=None):
        """Delegate directly to the underlying drafter (keeps adapter usable in MuseGlimmerDFlashSession)."""
        k_run = self.k if k is None else int(k)
        return self.d.draft(int(last), int(n0), k=k_run)

    # -- Feeding target features -------------------------------------------------------------------

    def _record_interval(self, i0, n):
        if i0 > self.hi or i0 < self.lo:
            self.lo = i0
        self.hi = i0 + n
        self.stats['injected'] += n

    def inject_taps(self, i0, tap_buf):
        """Inject native target tap_buf [n, n_target_layers, D] at positions i0 .. i0 + n - 1."""
        if tap_buf is None:
            return
        i0, n = int(i0), int(tap_buf.shape[0])
        if n <= 0:
            return
        self.d.inject_taps(i0, tap_buf)
        self._record_interval(i0, n)

    def inject(self, i0, feats):
        """Inject target features [n_target_layers, n, D] (Dflash35 / RefDFlash layout)."""
        if feats is None:
            return
        i0, n = int(i0), int(feats.shape[1])
        if n <= 0:
            return
        self.d.inject(i0, feats)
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
        win_lo = max(0, n0 - (self.d.window - 1))
        if self.hi < n0 or self.lo > win_lo:
            return False
        if win_lo < n0 and self.d.ring_tags.bad(win_lo, n0) is not None:
            return False
        return True

    def __call__(self, toks, k):
        """Draft k tokens after toks[-1] at position n0 = len(toks) - 1, or filler if window uncovered."""
        toks = [int(t) for t in toks]
        n0, k = len(toks) - 1, int(k)
        self.filler = False
        if k <= 0:
            return []
        k_run = min(k, self.d.T - 1)
        T_d = k_run + 1
        if self.hi > n0:
            self.hi = n0
        self.lo = min(self.lo, self.hi)
        if n0 < 0 or not self._covered(n0, T_d) or n0 + T_d > self.d.max_pos:
            self.filler = True
            self.stats['filler'] += 1
            return [toks[-1]] * k
        self.stats['rounds'] += 1
        out = list(self.d.draft(toks[-1], n0, k=k_run))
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


def _target_verify(target, token_ids, pos0, tap_layers):
    """Run T-token verify on either MuseGlimmerEngine (GPU) or MuseGlimmerRef (CPU).

    Returns (greedy_ids [T] list[int], tap_buf [T, n_taps, D]).
    """
    if _is_gpu_target(target):
        preds, taps = target.verify_t(token_ids, pos0=pos0, commit=0, want_argmax=True)
        return [int(x) for x in preds], taps
    logits, taps = target.forward(token_ids, tap_layers=tap_layers, return_taps=True, pos0=pos0)
    preds = [int(x) for x in np.argmax(logits, axis=-1)]
    return preds, taps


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


class MuseGlimmerDFlashSession:
    """Greedy-exact speculative decoding session coupling Muse-Glimmer target + official DFlash-2 drafter.

    Protocol per speculative round at position n0 with anchor token `last`:
      1. Drafter drafts k tokens [d_0, ..., d_{k-1}] for positions [n0+1 .. n0+k] using injected context < n0.
      2. Target verifies [last, d_0, ..., d_{k-1}] in a single T = k+1 pass at pos0 = n0, yielding
         greedy predictions [p_0, ..., p_k] and target taps [t_0, ..., t_k].
      3. Find longest prefix j in [0..k] where d_i == p_i for all i < j; bonus = p_j.
      4. Emit drafts[:j] + [bonus] (j + 1 tokens, identical to sequential T=1 greedy target decode).
      5. Rewind target SWA + Global KV cleanly via target.set_pos(n0 + j + 1).
      6. Inject accepted target taps t[0 : j + 1] at positions n0 .. n0 + j into drafter ring.
      7. Advance n0 <- n0 + j + 1, anchor <- bonus.
    """

    def __init__(self, target, drafter, k=None):
        self.target = target
        self.drafter = drafter
        self.layers_tgt = tuple(getattr(drafter, 'layers_tgt', getattr(target, 'tap_layers', (1, 13, 25, 37, 49))))
        max_k = int(getattr(drafter, 'k', getattr(drafter, 'block_size', 16) - 1))
        self.k = max_k if k is None else int(k)
        if not 1 <= self.k <= max_k:
            raise ValueError(f'MuseGlimmerDFlashSession: k={self.k} outside 1..{max_k}')
        self.max_ctx = int(getattr(target, 'max_ctx', 4096))
        self.pos = 0
        self.anchor = None
        self.reset_stats()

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
        self.reset_stats()

    def prefill(self, prompt_ids, chunk=16):
        """Prefill prompt_ids through target in chunks up to `chunk`, injecting all target taps into drafter.

        Returns the first greedy generated token (which becomes the anchor for position len(prompt_ids)).
        """
        ids = [int(x) for x in prompt_ids]
        if not ids:
            raise ValueError('MuseGlimmerDFlashSession.prefill: prompt_ids must be non-empty')
        if len(ids) >= self.max_ctx:
            raise ValueError(f'MuseGlimmerDFlashSession.prefill: prompt len {len(ids)} >= max_ctx {self.max_ctx}')

        self.reset()
        t0 = time.perf_counter()
        chunk = max(1, min(int(chunk), 16))
        p = 0
        last_pred = None
        while p < len(ids):
            step = min(chunk, len(ids) - p)
            preds, taps = _target_verify(self.target, ids[p:p + step], p, self.layers_tgt)
            _drafter_inject_taps(self.drafter, p, taps[:step])
            last_pred = int(preds[-1])
            p += step
        self.pos = len(ids)
        self.anchor = last_pred
        self.stats['prefill_tokens'] = len(ids)
        self.stats['prefill_s'] = time.perf_counter() - t0
        return last_pred

    def step_speculative(self, k=None, stop_ids=(), max_emit=None):
        """Run one speculative verify round starting at self.pos with self.anchor."""
        if self.anchor is None:
            raise RuntimeError('MuseGlimmerDFlashSession.step_speculative: call prefill() first')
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
            # Final single token (or context boundary): plain T=1 target step + inject 1 tap
            preds, taps = _target_verify(self.target, [self.anchor], n0, self.layers_tgt)
            bonus = int(preds[0])
            _drafter_inject_taps(self.drafter, n0, taps[:1])
            self.pos = n0 + 1
            self.anchor = bonus
            self.stats['fallback_t1'] += 1
            self.stats['emitted'] += 1
            return dict(emitted=[bonus], drafts=[], accepted=0, bonus=bonus, stopped=(bonus in stop))

        drafts = _drafter_draft(self.drafter, self.anchor, n0, k_run)
        verify_seq = [self.anchor] + drafts
        preds, taps = _target_verify(self.target, verify_seq, n0, self.layers_tgt)

        j = 0
        while j < k_run and preds[j] == drafts[j]:
            j += 1
        bonus = int(preds[j])
        emitted = drafts[:j] + [bonus]
        accepted = j
        stopped = False
        if stop:
            for idx, tok in enumerate(emitted):
                if tok in stop:
                    emitted = emitted[:idx + 1]
                    accepted = idx
                    bonus = int(tok)
                    stopped = True
                    break
        n_acc_pos = accepted + 1

        # Rewind target SWA + Global KV cleanly and inject ONLY accepted target taps!
        self.target.set_pos(n0 + n_acc_pos)
        _drafter_inject_taps(self.drafter, n0, taps[:n_acc_pos])

        self.pos = n0 + n_acc_pos
        self.anchor = bonus
        self.stats['rounds'] += 1
        self.stats['drafted'] += k_run
        self.stats['accepted'] += accepted
        self.stats['emitted'] += len(emitted)

        return dict(emitted=emitted, drafts=drafts, accepted=accepted, bonus=bonus, stopped=stopped)

    def generate(self, prompt_ids, max_new_tokens, stop_ids=(), k=None, prefill_chunk=16):
        """Prefill + speculative greedy decode up to max_new_tokens. Returns (generated_ids, summary_stats)."""
        max_new = int(max_new_tokens)
        if max_new <= 0:
            self.prefill(prompt_ids, chunk=prefill_chunk)
            return [], self.summary()
        stop = frozenset(int(x) for x in stop_ids)
        first = self.prefill(prompt_ids, chunk=prefill_chunk)
        out = [first]
        if first in stop or len(out) >= max_new:
            return out, self.summary()

        t0 = time.perf_counter()
        while len(out) < max_new:
            rem = max_new - len(out)
            res = self.step_speculative(k=k, stop_ids=stop, max_emit=rem)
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
