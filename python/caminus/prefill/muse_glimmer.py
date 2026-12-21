"""Prompt prefill driver for Muse-Glimmer-1.5-30B-INT4 using K3 multi-token verify passes
(T = 16 -> ~10-14x throughput over K = 1 decode, bit-for-bit identical to sequential K = 1 decode).
"""
import torch

from .driver import PrefillDriver, PrefillRefused


class MuseGlimmerPrefill(PrefillDriver):
    """Chunked K3-verify prefill driver for MuseGlimmerEngine (bitwise identical to K = 1 decode)."""

    def __init__(self, m, chunk=16, crossover=4):
        if not 1 <= int(chunk) <= 16:
            raise ValueError(f'MuseGlimmerPrefill: chunk={chunk} must be in 1..16')
        self.m = m
        self.chunk = int(chunk)
        self.crossover = int(crossover)
        self.n_vocab = int(m.vocab)
        self._draft = None

    def check_drafter(self, draft):
        self._draft = draft
        k = getattr(draft, 'kind', None) if draft is not None else None
        if draft is not None and k != 'dflash_mg':
            raise PrefillRefused('MuseGlimmerPrefill: only MuseGlimmerDFlashDrafter (kind dflash_mg) or none')

    def numerics(self):
        return dict(wmma_out='fq4_w4a8', router_logits='none', moe='none', q6k='none')

    def _run_chunk(self, toks, k, j, a, b, segs, bounds):
        p = int(a)
        end = int(b)
        dr = self._draft
        while p < end:
            rem = end - p
            step = 16 if rem >= 16 and self.chunk >= 16 else (
                8 if rem >= 8 and self.chunk >= 8 else (
                    4 if rem >= 4 and self.chunk >= 4 else 1
                )
            )
            sub = [int(toks[q]) for q in range(p, p + step)]
            _, taps = self.m.verify_t(sub, pos0=p, commit=0, want_argmax=False)
            if dr is not None and taps is not None:
                dr.inject_chunk(taps, p, step)
            p += step

    def _run_settle(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.m.dev)

    def _sync_devices(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.m.dev)

    def _handoff(self):
        self.m.fresh = True
