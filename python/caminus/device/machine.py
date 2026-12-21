"""The GPUs the guard watches and their lines, read from sysfs (docs/dev/packaging.md, "Guard"). caminus/share/guard.sh computes
the same in bash (`guard.sh --lines [ROOT]` prints it); caminus.device.capacity reads it from here, so the runtime's VRAM checks and the
guard's kill lines agree by construction (tests/packaging/test_packaging.py compares both on fixture trees and on this machine).

Watched: every amdgpu DRM card whose KFD node (matched by its render minor) is gfx1100 (gfx_target_version 110000, the target
the package ships), in DRM order. An iGPU or another target is not watched (its VRAM is a small carve-out the desktop uses: a
0.97 line would kill for nothing).
Kill line (MiB of sysfs mem_info_vram_used): floor(floor(total_MiB * 97 / 100) / 50) * 50, CLAUDE.md's 0.97 rounded down to
50 MiB: 24,560 -> 23,800 (the RX 7900 XTX), 20,464 -> 19,850 (the RX 7900 XT), the old fixed lines exactly.
Display-driving: a connected connector (cardN-*/status == 'connected') or boot_vga == 1; such a card keeps the prompt cache's
512 MiB reserve below its line (capacity.DISPLAY_RESERVE_MIB), the others the usual margin. Nothing here needs torch."""
import glob
import json
import os
import re
import subprocess
import sys

GFX_TARGET = 110000         # gfx1100
DISPLAY_RESERVE_MIB = 512   # kept free below the line of a card that drives a display (the desktop's own VRAM grows)
CAP_MARGIN_MIB = 256        # kept free below every card's guard line (caminus.device.capacity.MARGIN_MIB: allocator rounding,
                            # HIP's own growth); here so that a process without torch applies the same cap
NAMES = {(0x744c, 23): 'XTX', (0x744c, 24): 'XTX', (0x744c, 19): 'XT', (0x744c, 20): 'XT',   # (PCI device, total GiB) -> label
         (0x744c, 15): 'GRE', (0x744c, 16): 'GRE'}   # (the RX 7900 GRE shares the XTX / XT's device id: told apart by its 16 GB)
# the other gfx1100 cards by PCI device id alone (pci.ids): allowed as untested (caminus.device.host: status 'untested')
# (labels are one word: guard.sh --lines and caminus doctor split its output on spaces). 0x7449 is the W7800 48GB's own id
# in the upstream PCI ID database (pci-ids.ucw.cz, "Navi 31 [Radeon Pro W7800 48GB]", added 2026-05; older pci.ids
# copies lack it); the 32 GB W7800 is 0x745e
UNTESTED = {0x7448: 'W7900', 0x744a: 'W7900', 0x744b: 'W7900D', 0x745e: 'W7800', 0x7449: 'W7800-48GB'}


def _read(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except OSError:
        return None


def line_mib(total_mib):
    """the guard's kill line for a card of total_mib MiB (integers, as guard.sh computes it)"""
    return (int(total_mib) * 97 // 100) // 50 * 50


def _kfd_targets(root):
    """{render minor: gfx_target_version} from the KFD topology"""
    out = {}
    for p in glob.glob(os.path.join(root, 'sys', 'class', 'kfd', 'kfd', 'topology', 'nodes', '*', 'properties')):
        kv = {}
        for line in (_read(p) or '').splitlines():
            w = line.split()
            if len(w) == 2 and w[1].lstrip('-').isdigit():
                kv[w[0]] = int(w[1])
        if kv.get('drm_render_minor') and kv.get('gfx_target_version'):
            out[kv['drm_render_minor']] = kv['gfx_target_version']
    return out


_WIN32_CARDS_CACHE = None


def _win32_display_names():
    """Set of GPU names (lowercase) currently driving a Windows display mode."""
    try:
        out = subprocess.check_output(
            ['powershell', '-NoProfile', '-Command',
             'Get-CimInstance Win32_VideoController | Where-Object { $_.VideoModeDescription } | Select-Object -ExpandProperty Name'],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        )
        return {line.strip().lower() for line in out.splitlines() if line.strip()}
    except (OSError, subprocess.SubprocessError):
        return set()


def _win32_label(name):
    n = (name or '').upper()
    if '7900 XTX' in n:
        return 'XTX'
    if '7900 XT' in n:
        return 'XT'
    if '7900 GRE' in n:
        return 'GRE'
    if 'W7900D' in n:
        return 'W7900D'
    if 'W7900' in n:
        return 'W7900'
    if 'W7800' in n:
        return 'W7800'
    return (name or 'gpu').replace(' ', '-')


def _win32_gfx_code(gcn):
    m = re.match(r'gfx(\d+)(\d)(\d|[a-f])$', (gcn or '').lower())
    if not m:
        return None
    return int(m.group(1)) * 10000 + int(m.group(2)) * 100 + int(m.group(3), 16)


def _win32_cards():
    """Enumerate AMD GPUs on Windows via an isolated child process so the parent's HIP runtime stays uninitialized."""
    global _WIN32_CARDS_CACHE
    if _WIN32_CARDS_CACHE is not None:
        return [dict(c) for c in _WIN32_CARDS_CACHE]
    probe = (
        'import json, torch\n'
        'out = []\n'
        'if getattr(torch.version, "hip", None) and torch.cuda.is_available():\n'
        '    for i in range(torch.cuda.device_count()):\n'
        '        p = torch.cuda.get_device_properties(i)\n'
        '        free, tot = torch.cuda.mem_get_info(i)\n'
        '        dom = int(getattr(p, "pci_domain_id", 0))\n'
        '        bus = int(getattr(p, "pci_bus_id", 0))\n'
        '        dev = int(getattr(p, "pci_device_id", 0))\n'
        '        out.append({"hip": i, "name": p.name, "pci": f"{dom:04x}:{bus:02x}:{dev:02x}.0",\n'
        '                    "total_mib": int(p.total_memory) >> 20, "used_mib": (tot - free) / (1 << 20),\n'
        '                    "gcn": getattr(p, "gcnArchName", ""), "wgp": int(p.multi_processor_count)})\n'
        'print(json.dumps(out))\n'
    )
    env = dict(os.environ)
    env.pop('HIP_VISIBLE_DEVICES', None)
    raw = subprocess.check_output([sys.executable, '-c', probe], env=env, text=True, stderr=subprocess.DEVNULL, timeout=30)
    devs = json.loads(raw.strip().splitlines()[-1])
    disp = _win32_display_names()
    out = []
    for d in devs:
        total_mib = int(d['total_mib'])
        gfx = _win32_gfx_code(d.get('gcn', ''))
        watched = gfx == GFX_TARGET
        display = (d.get('name', '').strip().lower() in disp)
        label = _win32_label(d.get('name', ''))
        out.append(dict(
            card=f'card{d["hip"]}',
            dev=f'win32:hip:{d["hip"]}',
            pci=d['pci'],
            label=label,
            total_mib=total_mib,
            gfx=gfx,
            watched=watched,
            minor=d['hip'],
            line_mib=line_mib(total_mib) if watched else None,
            display=display,
            reserve_mib=(DISPLAY_RESERVE_MIB if display else 0) if watched else None,
            hip=int(d['hip']),
            win_used_mib=float(d['used_mib']),
        ))
    _WIN32_CARDS_CACHE = out
    return [dict(c) for c in out]


def cards(root='/'):
    """every amdgpu DRM card under root: dicts (card, dev, pci, label, total_mib, gfx, watched, minor, line_mib, display, reserve_mib)
    in DRM order. line_mib / reserve_mib are None for a card the guard does not watch"""
    if sys.platform == 'win32' and root == '/':
        return _win32_cards()
    tgt = _kfd_targets(root)
    out = []
    drm = os.path.join(root, 'sys', 'class', 'drm')
    names = [n for n in os.listdir(drm) if re.fullmatch(r'card\d+', n)] if os.path.isdir(drm) else []
    for n in sorted(names, key=lambda s: int(s[4:])):
        dev = os.path.join(drm, n, 'device')
        total = _read(os.path.join(dev, 'mem_info_vram_total'))
        if total is None or _read(os.path.join(dev, 'vendor')) not in ('0x1002', None):
            continue
        total_mib = int(total) >> 20
        minor = None
        for r in glob.glob(os.path.join(dev, 'drm', 'renderD*')):
            m = re.search(r'renderD(\d+)$', r)
            if m: minor = int(m.group(1))
        gfx = tgt.get(minor)
        pci = None
        for line in (_read(os.path.join(dev, 'uevent')) or '').splitlines():
            if line.startswith('PCI_SLOT_NAME='):
                pci = line.split('=', 1)[1]
        conn = any(_read(s) == 'connected' for s in glob.glob(os.path.join(drm, n + '-*', 'status')))
        display = conn or _read(os.path.join(dev, 'boot_vga')) == '1'
        did = _read(os.path.join(dev, 'device'))
        did = int(did, 16) if did else None
        label = NAMES.get((did, total_mib // 1024)) or UNTESTED.get(did, n)
        watched = gfx == GFX_TARGET
        out.append(dict(card=n, dev=dev, pci=pci, label=label, total_mib=total_mib, gfx=gfx, watched=watched, minor=minor,
                        line_mib=line_mib(total_mib) if watched else None, display=display,
                        reserve_mib=(DISPLAY_RESERVE_MIB if display else 0) if watched else None))
    return out


def watched(root='/'):
    return [c for c in cards(root) if c['watched']]


def guard_lines(root='/'):
    """{DRM card name: kill line MiB} of the watched cards (capacity.GUARD_LINE_MIB)"""
    return {c['card']: c['line_mib'] for c in watched(root)}


def by_card(card_dev, root='/'):
    """the cards() entry of a /sys/class/drm/cardN/device path (None when not found)"""
    if card_dev is None:
        return None
    n = os.path.basename(os.path.dirname(card_dev.rstrip('/')))
    for c in cards(root):
        if c['card'] == n:
            return c
    return None
