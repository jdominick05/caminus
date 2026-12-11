"""The model catalog: every model the agent's providers serve, with what each can do, found by asking them.

A provider is one endpoint the resident can reach (directly, or through the owner's key relay, which adds the key):

- local      the Caminus server (OpenAI-compatible): GET /v1/models, the window and vision from GET /props (n_ctx,
             modalities.vision)
- anthropic  the Messages API: GET /v1/models gives max_input_tokens (the window), max_tokens (the output cap) and a
             capabilities tree (thinking types, effort levels). Prices are not in it: the transport's price table.
- deepinfra  OpenAI-compatible at https://api.deepinfra.com/v1/openai: GET {base}/models gives metadata.context_length,
             max_tokens, pricing ($ per 1M input / output / cache-read tokens) and tags (chat, vision, reasoning,
             reasoning_effort, prompt_cache). Reasoning is set with reasoning_effort (none, low, medium, high).
- mistral    Mistral AI Studio, OpenAI-compatible at https://api.mistral.ai/v1 (through the owner's relay): GET
             {base}/models gives capabilities (completion_chat, function_calling, vision), max_context_length and
             aliases, and no prices: the owner's relay adds each priced model's `pricing` from its price file (the
             agent's spend meter needs them). No output cap.
- meta       the Meta Model API (the Muse models), OpenAI-compatible at https://api.meta.ai/v1 (through the owner's relay):
             GET {base}/models gives ids only, so each Muse chat model's window, output cap and levels come from Meta's
             docs (META_MODELS) and its prices from the transport's table (model.META_PRICES).
- opencode-go  OpenCode Go (the subscription), through the owner's relay; the provider's endpoint is the plan's root
             (https://opencode.ai/inference/go, or the relay's http://127.0.0.1:8769/inference/go): GET {root}/v1/models
             gives everything (window, output cap, prices with long-context tiers and peak-hour multipliers, levels,
             image types, tools, the native API, whether prompts train a model). Each model is reached through its
             native API under the root (OPENCODE_PATHS: Chat Completions or Messages; transport() gives the pair).
             OpenCode Zen (pay as you go) is the same API under another root.
- openai     any other OpenAI-compatible server: GET {base}/models, ids only.

Every model is normalized to one entry: id, provider, context, max_output, efforts (the levels /effort offers, empty
when there is no control), thinking ('adaptive', 'toggle' or ''), vision, prices ($/1M: input, output, cache_read) or
None. The catalog is cached in the agent home (models.json) and refreshed on demand; a provider that cannot be reached
keeps its last entries, marked stale. What a provider does not say stays unknown (None), never guessed.
"""
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

KINDS = ('local', 'anthropic', 'deepinfra', 'mistral', 'meta', 'opencode-go', 'openai')
# OpenCode's plans (Go today; Zen is the same API under another root): the transport sends each conversation's session
# id and Ember's own user agent to them, and background work stays off them by default (brain.py)
OPENCODE = ('opencode-go',)
# an OpenCode model's native API -> (the transport's api, its path under the plan's root). Chat Completions and Messages
# are native; a Responses-native text model is reached through Chat Completions, which Console translates (tool calls
# through it were checked live, 2026-11-18; its reasoning was not). Gemini's generate-content is left out.
OPENCODE_PROTOCOLS = {'chat-completions': 'openai', 'messages': 'anthropic', 'responses': 'openai'}
OPENCODE_PATHS = {'openai': '/openai/v1', 'anthropic': '/anthropic/v1'}
TIMEOUT = 20
ANTHROPIC_EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')
DEEPINFRA_EFFORTS = ('none', 'low', 'medium', 'high')
# DeepInfra's metadata.max_tokens repeats the context length (checked 11-15: 1048576 on 1M models); its docs give a hard
# output cap of 16384 tokens for most models, so that is the cap where the metadata says more.
DEEPINFRA_OUTPUT_CAP = 16384


def _get(url, headers, opener, timeout=TIMEOUT, limit=8 * 1024 * 1024):
    req = urllib.request.Request(url, None, {'Accept': 'application/json', **headers})
    with opener(req, timeout=timeout) as r:
        raw = r.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f'reply larger than {limit // 1024} KiB')
    return json.loads(raw)


def _root(endpoint):
    e = endpoint.rstrip('/')
    return e[:-3] if e.endswith('/v1') else e


def anthropic_entries(data, provider):
    out = []
    for m in data.get('data') or []:
        caps = m.get('capabilities') or {}
        effort = caps.get('effort') or {}
        efforts = [lv for lv in ANTHROPIC_EFFORTS if (effort.get(lv) or {}).get('supported')] \
            if effort.get('supported') else []
        types = (caps.get('thinking') or {}).get('types') or {}
        thinking = 'adaptive' if (types.get('adaptive') or {}).get('supported') else \
            'toggle' if (types.get('enabled') or {}).get('supported') else ''
        out.append(dict(id=m['id'], name=m.get('display_name') or m['id'], provider=provider,
                        context=m.get('max_input_tokens'), max_output=m.get('max_tokens'), efforts=efforts,
                        thinking=thinking, vision=bool((caps.get('image_input') or {}).get('supported')),
                        prices=None))
    return out


def deepinfra_entries(data, provider):
    out = []
    for m in data.get('data') or []:
        meta = m.get('metadata') or {}
        tags = set(meta.get('tags') or [])
        if meta and 'chat' not in tags and 'vlm' not in tags:
            continue                                     # embeddings, images, speech: not a brain
        p = meta.get('pricing') or {}
        r = lambda v: None if v is None else round(float(v), 6)
        prices = dict(input=r(p['input_tokens']), output=r(p['output_tokens']),
                      cache_read=r(p.get('cache_read_tokens'))) if 'input_tokens' in p and 'output_tokens' in p else None
        cap = meta.get('max_tokens')
        cap = min(cap, DEEPINFRA_OUTPUT_CAP) if isinstance(cap, int) else DEEPINFRA_OUTPUT_CAP
        out.append(dict(id=m['id'], name=m['id'], provider=provider, context=meta.get('context_length'),
                        max_output=cap,
                        efforts=list(DEEPINFRA_EFFORTS) if 'reasoning_effort' in tags else [],
                        thinking='toggle' if 'reasoning' in tags or 'reasoning_effort' in tags else '',
                        vision='vision' in tags, prices=prices))
    return out


# The reasoning levels each Mistral model takes (capabilities.reasoning only says whether it reasons at all): the cards
# and docs.mistral.ai/capabilities/reasoning, 2026-11. A reasoning model not listed takes low / medium / high.
MISTRAL_EFFORTS = (
    (r'^mistral-large-(4|latest)', ['low', 'medium', 'high']),
    (r'^(mistral-medium-|magistral-medium-)', ['none', 'high']),
    (r'^zai-glm-5-3', ['low', 'high', 'max']),
)


def mistral_efforts(model_id, caps):
    if not caps.get('reasoning'):
        return []
    import re
    for pat, levels in MISTRAL_EFFORTS:
        if re.search(pat, model_id):
            return list(levels)
    return ['low', 'medium', 'high']


def mistral_entries(data, provider):
    """Chat models that call tools (the agent's loop needs both); an alias of another listed id is left out, kept in
    its entry's aliases (find takes it: ministral-8b-latest is listed as ministral-8b-2512)."""
    out, seen = [], set()
    for m in data.get('data') or []:
        caps = m.get('capabilities') or {}
        if not (caps.get('completion_chat') and caps.get('function_calling')) or m.get('deprecation'):
            continue
        if m['id'] in seen:
            continue
        seen.update([m['id'], *(m.get('aliases') or [])])
        p = m.get('pricing') or {}          # (added by the owner's relay from its price file; Mistral lists none)
        prices = dict(input=float(p['input']), output=float(p['output']),
                      cache_read=float(p.get('cache_read', p['input']))) if 'input' in p and 'output' in p else None
        out.append(dict(id=m['id'], name=m.get('name') or m['id'], provider=provider, context=m.get('max_context_length'),
                        max_output=None, efforts=mistral_efforts(m['id'], caps), thinking='', vision=bool(caps.get('vision')),
                        prices=prices, aliases=[a for a in m.get('aliases') or [] if a != m['id']]))
    return out


# The Muse chat models, from dev.meta.ai/docs (models, muse-ember, muse-spark, muse-wonder, reasoning), 2026-11-17. Each
# reads images (video, audio and PDF too) and calls tools; reasoning_effort runs minimal .. max and never none (a 400:
# they always reason; the docs list the levels for Ember, Wonder and Spark 1.3, and give Spark 1.2 / 1.1 only the
# parameter, so their list is assumed the same). Only Muse Ember (Meta)'s output cap is published; the others' stays
# unknown. The name says Meta's: the harness is called Ember too. A listed id not here (images, voice, segmentation,
# Contributor mode) is not a brain.
META_MODELS = {
    'muse-ember-1.0': dict(name='Muse Ember (Meta)', context=1_048_576, max_output=524_288),
    'muse-spark-1.3': dict(name='Muse Spark 1.3 (Meta)', context=1_048_576, max_output=None),
    'muse-spark-1.2': dict(name='Muse Spark 1.2 (Meta)', context=1_048_576, max_output=None),
    'muse-spark-1.1': dict(name='Muse Spark 1.1 (Meta)', context=1_048_576, max_output=None),
    'muse-wonder-1.0': dict(name='Muse Wonder (Meta)', context=1_048_576, max_output=None),
}


def meta_entries(data, provider):
    """The listed Muse chat models Caminus has Meta's facts and prices for; prices shows the first tier (Muse Ember's
    long-prompt rates are metered from model.META_PRICES)."""
    from .model import META_PRICES
    from .effort import MUSE_EFFORTS
    out = []
    for m in data.get('data') or []:
        facts = META_MODELS.get(m.get('id')) if isinstance(m, dict) else None
        if not facts or m['id'] not in META_PRICES:
            continue
        first = META_PRICES[m['id']][0]
        out.append(dict(id=m['id'], name=facts['name'], provider=provider, context=facts['context'],
                        max_output=facts['max_output'], efforts=list(MUSE_EFFORTS), thinking='', vision=True,
                        prices=dict(input=first[0], output=first[1], cache_read=first[2])))
    return out


def opencode_protocol(m):
    """The transport's api for a listed OpenCode model (OPENCODE_PROTOCOLS: its native API, Chat Completions before
    Responses), or None when Ember speaks none of its APIs."""
    apis = m.get('api') if isinstance(m.get('api'), dict) else {}
    for native in ('chat-completions', 'messages', 'responses'):
        if native in apis:
            return OPENCODE_PROTOCOLS[native]
    return None


def opencode_offered(m):
    """Whether Ember offers (and the relay allows) a listed OpenCode model: a chat model that calls tools, reached
    through an API Ember speaks, whose prompts the list says train no model (go.training false: a row that does not
    say is left out with the Contributor models, free ones too)."""
    if not isinstance(m, dict) or not isinstance(m.get('id'), str) or m.get('type') != 'chat':
        return False
    if (m.get('go') or {}).get('training') is not False or 'contributor' in m['id']:
        return False
    return bool(((m.get('capabilities') or {}).get('tools') or {}).get('supported')) and opencode_protocol(m) is not None


def opencode_row(m):
    """A listed OpenCode model's prices in model.PRICES' row form (USD per million: input, output, cache read, cache
    write; below and above a context length), or None when it lists none. Its `context.gt` overrides are the
    long-context tier (Claude Haiku 5.5 past 100K, MiniMax M3 past 512K): the lowest line, at the highest rates listed
    past it, so a model with several tiers errs high. A cache rate it does not list is that tier's input rate."""
    text = ((m.get('cost') or {}).get('text') or {}) if isinstance(m, dict) else {}
    inp, out = text.get('input') or {}, text.get('output') or {}

    def tiers(side):
        return [side] + [ov for ov in side.get('overrides') or []
                         if isinstance(((ov.get('when') or {}).get('context') or {}).get('gt'), int)]
    def cache(t, k):
        v = (t.get('cache') or {}).get(k, t['price'])
        return float(max(v.values()) if isinstance(v, dict) else v)   # (a write rate per lifetime: the highest)
    try:
        low = (float(inp['price']), float(out['price']), cache(inp, 'read'), cache(inp, 'write'))
        ins, outs = tiers(inp), tiers(out)
        lines = [ov['when']['context']['gt'] for ov in ins[1:] + outs[1:]]
        if not lines:
            return (low, low, 10**9)
        high = (max(float(t['price']) for t in ins), max(float(t['price']) for t in outs),
                max(cache(t, 'read') for t in ins), max(cache(t, 'write') for t in ins))
        return (low, high, min(lines))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


_DAYS = ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')
_TESTS = {'in': lambda a, b: isinstance(b, list) and a in b, 'eq': lambda a, b: a == b, 'gte': lambda a, b: a >= b,
          'gt': lambda a, b: a > b, 'lte': lambda a, b: a <= b, 'lt': lambda a, b: a < b}


def _holds(cond, now):
    """Whether a price multiplier's `when` holds at now (UTC): True, False, or None for a test this code does not know
    (utc_days, utc_hours and date comparisons, any / all of them)."""
    if not isinstance(cond, dict):
        return None
    result = True
    for key, test in cond.items():
        if key in ('any', 'all'):
            parts = [_holds(c, now) for c in test or []] if isinstance(test, list) else [None]
            hit, miss = (True, False) if key == 'any' else (False, True)
            r = hit if hit in parts else None if None in parts else miss
        elif key in ('utc_days', 'utc_hours', 'date') and isinstance(test, dict) and test:
            value = {'utc_days': _DAYS[now.weekday()], 'utc_hours': now.strftime('%H:%M'),
                     'date': now.strftime('%Y-%m-%d')}[key]
            try:
                r = all(_TESTS[op](value, b) for op, b in test.items()) if set(test) <= set(_TESTS) else None
            except TypeError:
                r = None
        else:
            r = None
        if r is False:
            return False
        if r is None:
            result = None
    return result


def opencode_multiplier(m, now=None):
    """The largest price multiplier a listed OpenCode model's rules apply now (DeepSeek V4.1 Flash costs twice as much
    on weekday peak hours); a rule this code cannot evaluate counts as applying, so an estimate errs high. 1 without
    rules."""
    import datetime
    now = now or datetime.datetime.now(datetime.timezone.utc)
    factors = [1.0]
    for rule in ((m.get('cost') or {}).get('multipliers') or []) if isinstance(m, dict) else []:
        try:
            if _holds(rule.get('when'), now) is not False:
                factors.append(float(rule['factor']))
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return max(factors)


# the billing sources whose $0 is real: the Go allowance (each plan's) and a free model; any other $0 is suspect
OPENCODE_FREE_SOURCES = ('go', 'go-plus', 'go-teams', 'free')


def opencode_charge(usage):
    """What an OpenCode reply says it charged (usage.cost beside usage.opencode), when it can be trusted: a finite
    amount of at least 0, and 0 only from the Go allowance or a free model; else None, and the caller books the
    list-price estimate (the relay's cap and the agent's meter, model.price, use this one rule)."""
    import math
    if not isinstance(usage, dict) or not isinstance(usage.get('opencode'), dict):
        return None
    cost = usage.get('cost')
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
        return None
    if cost == 0 and usage['opencode'].get('billing_source') not in OPENCODE_FREE_SOURCES:
        return None
    return float(cost)


def opencode_entries(data, provider):
    """The listed OpenCode models Ember offers (opencode_offered), with the API each is reached through (protocol) and
    its prices: the first tier, the long-context tier under `long` (model.remember_prices meters both)."""
    from .effort import WIRE
    out = []
    for m in data.get('data') or []:
        if not opencode_offered(m):
            continue
        limit, caps = m.get('limit') or {}, m.get('capabilities') or {}
        reasoning = caps.get('reasoning') or {}
        row = opencode_row(m)
        prices = None
        if row:
            prices = dict(input=row[0][0], output=row[0][1], cache_read=row[0][2], cache_write=row[0][3])
            if row[2] < 10**9:
                prices['long'] = dict(above=row[2], input=row[1][0], output=row[1][1], cache_read=row[1][2],
                                      cache_write=row[1][3])
        window = limit.get('input') if isinstance(limit.get('input'), int) else limit.get('context')
        out.append(dict(id=m['id'], name=m.get('name') or m['id'], provider=provider, context=window,
                        max_output=limit.get('output'),
                        efforts=[lv for lv in WIRE if lv in (reasoning.get('effort') or [])],
                        thinking='toggle' if reasoning.get('toggle') else '',
                        vision=any(str(t).startswith('image') for t in (m.get('modalities') or {}).get('input') or []),
                        prices=prices, protocol=opencode_protocol(m)))
    return out


def plan_root(endpoint):
    """An OpenCode provider's root (https://opencode.ai/inference/go, or the relay's), from it or from a model's API
    address under it (with its /v1 or, as an SDK's base URL names it, without)."""
    e = endpoint.rstrip('/')
    for suffix in (*OPENCODE_PATHS.values(), *(p[:-len('/v1')] for p in OPENCODE_PATHS.values()), '/v1'):
        if e.endswith(suffix):
            return e[:-len(suffix)]
    return e


def transport(spec, entry=None):
    """(endpoint, api) the transport uses for a provider's model: the provider's endpoint and its kind's api; an
    OpenCode model's native API under the plan's root (the entry's protocol)."""
    kind = spec.get('kind')
    if kind in OPENCODE:
        api = (entry or {}).get('protocol') or 'openai'
        return plan_root(spec['endpoint']) + OPENCODE_PATHS[api], api
    return spec['endpoint'], 'anthropic' if kind == 'anthropic' else 'openai'


def openai_entries(data, provider):
    return [dict(id=m['id'], name=m['id'], provider=provider, context=None, max_output=None, efforts=[],
                 thinking='', vision=False, prices=None) for m in data.get('data') or []]


def local_entries(data, provider, context=None, vision=False):
    """A local Caminus server's models, one entry per base model: its -low / -xhigh / -nothink ids are that model's
    effort levels (effort.py), not models of their own. efforts lists the scale (every level runs as the nearest the
    model has); variants maps a level to the id that runs it; max_output is the card's (the reply limit: up to 64K).
    vision is /props' modalities.vision (llama-server's key; caminus serve reports false: K3 has no vision path)."""
    from . import effort
    ids = [m['id'] for m in data.get('data') or []]
    out = []
    for base, variants in effort.group_local(ids).items():
        cfg = dict(provider_kind='local', model=base, model_variants=variants)
        line = effort.line(cfg)
        out.append(dict(id=base, name=base, provider=provider, context=context,
                        max_output=effort.card(base).get('max_output'), efforts=list(effort.LEVELS) if line else [],
                        variants=variants, thinking='', vision=vision, prices=None))
    return out


def discover(name, spec, opener=urllib.request.urlopen, key=None):
    """One provider's entries. spec: {kind, endpoint}. key: an API key to send (none through a relay)."""
    kind, base = spec.get('kind', 'openai'), spec['endpoint'].rstrip('/')
    if kind not in KINDS + ('auto',):
        raise ValueError(f'unknown provider kind {kind!r}')
    if kind == 'anthropic':
        headers = {'anthropic-version': '2023-06-01', **({'x-api-key': key} if key else {})}
        data = _get(_root(base) + '/v1/models?limit=1000', headers, opener)
        return anthropic_entries(data, name)
    headers = {'Authorization': 'Bearer ' + key} if key else {}
    if kind in OPENCODE:
        return opencode_entries(_get(plan_root(base) + '/v1/models', headers, opener), name)
    data = _get(base + '/models', headers, opener)
    if kind == 'auto':
        # (agent init, before any provider is configured: model_vision) the list's own shape says whose it is
        rows = [m for m in data.get('data') or [] if isinstance(m, dict)]
        kind = ('deepinfra' if any(isinstance(m.get('metadata'), dict) for m in rows) else
                'opencode-go' if any(isinstance(m.get('api'), dict) and isinstance(m.get('cost'), dict) for m in rows) else
                'mistral' if any(isinstance(m.get('capabilities'), dict) for m in rows) else
                'meta' if any(m.get('id') in META_MODELS for m in rows) else 'local')
    if kind == 'deepinfra':
        return deepinfra_entries(data, name)
    if kind == 'mistral':
        return mistral_entries(data, name)
    if kind == 'meta':
        return meta_entries(data, name)
    if kind in OPENCODE:
        return opencode_entries(data, name)
    if kind == 'local':
        try:
            props = _get(_root(base) + '/props', headers, opener)
        except (OSError, ValueError, urllib.error.HTTPError):
            props = {}
        return local_entries(data, name, props_window(props), bool((props.get('modalities') or {}).get('vision')))
    return openai_entries(data, name)


def providers(config):
    """The configured providers: config `providers` {name: {kind, endpoint[, relay]}}, plus the agent's own endpoint:
    its named provider, or, for a brain with none (a session switcher session, an `agent init` one), the local server
    it talks to, as `local`, once that server has shown it is Caminus (provider_kind local: _local_effort records it;
    or effort ids read from it before that). Without that proof nothing is added: the key relay listens on loopback too, and a
    /model pick from it as a local provider would drop its prices."""
    out = dict(config.get('providers') or {})
    own, endpoint = config.get('provider'), (config.get('endpoint') or '').rstrip('/')
    if own and own not in out and endpoint:
        kind = config.get('provider_kind') or ('anthropic' if config.get('api') == 'anthropic' else 'openai')
        # (an OpenCode brain's endpoint is its model's API under the plan's root: the provider is the root)
        out[own] = dict(kind=kind, endpoint=plan_root(endpoint) if kind in OPENCODE else endpoint,
                        **(dict(relay=True) if config.get('relay') else {}))
    elif (not own and endpoint and (config.get('provider_kind') == 'local' or config.get('model_variants'))
          and local_candidate(config) and all((s.get('endpoint') or '').rstrip('/') != endpoint for s in out.values())):
        name, n = 'local', 2
        while name in out:                  # (a configured `local` on another server keeps its name)
            name, n = f'local{n}', n + 1
        out[name] = dict(kind='local', endpoint=endpoint)
    return out


def local_candidate(config):
    """Whether the agent's own brain may be a local Caminus server: provider_kind local, or a config from before
    providers (agent init, create --model) on a loopback endpoint that is neither marked relayed nor the Messages API.
    A candidate without provider_kind is local only when its /props says so (local_brain): the key relay listens on
    loopback too, and init writes no provider_kind or relay for it."""
    kind = config.get('provider_kind')
    if kind:
        return kind == 'local'
    if config.get('relay') or config.get('api') == 'anthropic' or not config.get('endpoint'):
        return False
    from .model import LOOPBACK
    return urllib.parse.urlsplit(config['endpoint']).hostname in LOOPBACK


LOCAL_READ = 512 * 1024   # a local server's /models (a few ids) and /props (its chat template among them): at most this


def caminus_props(endpoint, opener=urllib.request.urlopen, timeout=3):
    """A local server's /props when it names the engine as `caminus serve` does (engine: caminus), else None. Raises
    when the server cannot be reached or answers garbage, so a caller can tell "not Caminus" from "not asked"."""
    props = _get(_root(endpoint) + '/props', {}, opener, timeout, LOCAL_READ)
    return props if isinstance(props, dict) and props.get('engine') == 'caminus' else None


def props_window(props):
    """The context window a server's /props reports: n_ctx (caminus serve), else default_generation_settings.n_ctx
    (llama-server keeps it only there); None unless it is an integer of at least 1024. The one reading of that field:
    the catalog, local_window and Model.context_size use it."""
    if not isinstance(props, dict):
        return None
    for n in (props.get('n_ctx'), (props.get('default_generation_settings') or {}).get('n_ctx')):
        if isinstance(n, int) and not isinstance(n, bool) and n >= 1024:
            return n
    return None


def window_candidate(config):
    """Whether local_window asks this brain's server: a local candidate, or a plain openai provider on loopback (a
    Caminus server added that way; its /props then decides). Never the Messages API or a relayed brain."""
    if config.get('provider_kind') == 'openai':
        config = dict(config, provider_kind=None)
    return local_candidate(config)


def local_window(config, opener=urllib.request.urlopen, timeout=2):
    """A local brain's window as its server reports it now (props_window). None for a brain that is not a local
    candidate, a server that cannot be reached, or one that is not Caminus (asked unless provider_kind is local: the key
    relay listens on loopback too). A Caminus server added as a plain openai provider counts when its /props names the
    engine. Never stored: window() combines it with the config each time it is asked."""
    if not window_candidate(config):
        return None
    if config.get('provider_kind') == 'openai':
        config = dict(config, provider_kind=None)
    try:
        if config.get('provider_kind') == 'local':
            props = _get(_root(config['endpoint']) + '/props', {}, opener, timeout, LOCAL_READ)
        else:
            props = caminus_props(config['endpoint'], opener, timeout)
    except (OSError, ValueError, urllib.error.HTTPError):
        return None
    return props_window(props)


def window(config, served, local):
    """The window a brain works in; status, the panel and compaction (Model.context_size) all read this one figure.
    served: what its server reports now (local_window), or None. local: not a paid brain (Model.remote false).
    - A local brain: the server's window, which `caminus serve` sizes per mode (262K native, 1M long), limited by
      context_cap when the owner set one (init --context). Its stored context is a figure copied from a catalog or a
      sibling session (/model before this, create --from), maybe from another mode of the same server: used only while
      the server says nothing, never as a limit.
    - A paid brain: its stored context (the catalog's maximum or the owner's), as before.
    None when nothing is known: Model.context_size then asks the endpoint's /props whatever its engine."""
    def valid(n):
        return n if isinstance(n, int) and not isinstance(n, bool) and n >= 1024 else None
    cap = valid(config.get('context_cap')) if local else None
    if local and valid(served):
        return min(served, cap) if cap else served
    return cap or valid(config.get('context'))


STATUS_VERSION = 1   # the /caminus/status layout read here (caminus serve's stats.STATUS_VERSION; the panel reads the same)


def decode_tps(status):
    """A Caminus server's decode speed from its /caminus/status: 1000 / decode.ms_per_token (the engine's mean over its
    recent passes), rounded to 0.1 tok/s; None for another engine, another status layout or no passes yet. The one
    reading of that figure: `caminus ps` / the servers list (cmd/manage.py) and Ember's live speed use it."""
    if not isinstance(status, dict) or status.get('engine') != 'caminus' or status.get('version') != STATUS_VERSION:
        return None
    ms = (status.get('decode') or {}).get('ms_per_token')
    if isinstance(ms, bool) or not isinstance(ms, (int, float)) or ms <= 0:
        return None
    return round(1000.0 / ms, 1)


def local_brain(config, opener=urllib.request.urlopen, timeout=3):
    """Ask the agent's local server which model it serves and that model's effort ids: (base id, {level: id}), or None
    when it cannot be reached, is not a Caminus server (its /props engine; asked unless provider_kind is local) or
    names no such model. The configured id when the server lists it; an effort id (k3-coder-low) its base; else its
    only model (with several, its default: /props model_alias). The session switcher stores the catalog name (coder),
    and the server runs an id it does not list as its default model."""
    from . import effort
    base = config['endpoint'].rstrip('/')
    props = None
    try:
        if config.get('provider_kind') != 'local':
            props = caminus_props(base, opener, timeout)
            if props is None:
                return None
        groups = local_entries(_get(base + '/models', {}, opener, timeout, LOCAL_READ), '')
        groups = {m['id']: m['variants'] for m in groups}
        model = config.get('model') or ''
        if model not in groups:
            bases = [model[:-len(s)] for s in effort.SUFFIX.values() if model.endswith(s) and model[:-len(s)] in groups]
            if bases:
                model = bases[0]
            elif len(groups) == 1:
                model = next(iter(groups))
            else:
                props = props or _get(_root(base) + '/props', {}, opener, timeout, LOCAL_READ)
                model = props.get('model_alias') if props.get('model_alias') in groups else None
    except (OSError, ValueError, AttributeError, KeyError, TypeError, http.client.HTTPException):
        return None             # (HTTPError is an OSError; HTTPException: a cut-off read, IncompleteRead)
    return (model, groups[model]) if model else None


def path(home):
    return Path(home) / 'models.json'


def load(home):
    try:
        return json.loads(path(home).read_text())
    except (OSError, ValueError):
        return dict(updated=None, providers={}, models=[])


def local_effort(conf, keep_level=False):
    """A local brain stored without its effort ids (a session switcher session: create --model stores the catalog name
    and no provider; or a /model pick from a catalog written before the ids were grouped) asks its server for them:
    the id it serves and its -low / -xhigh / -nothink ids (catalog.local_brain). A stored effort id (k3-coder-nothink)
    becomes its base at that level, as /model takes one. keep_level: an existing session keeps the level it ran (the
    server runs its base id at medium) instead of moving to the lab's default and re-reading the conversation. A
    server that answered as Caminus is recorded as provider_kind local, effort ids or not (catalog.providers lists it).
    True when conf changed; nothing changes when the server cannot be reached.

    One copy, in the catalog: `agent model`, `/effort`, `models`, `create --model`, `agent connect` and a delegate
    child's brain all read it here (`_local_effort` in cli.py was a second copy, and `apply_entry` had none: a child
    of a local brain never got its effort ids - #384 review, P1 Growth)."""
    if conf.get('model_variants') or not local_candidate(conf):
        return False
    got = local_brain(conf)
    if not got:
        return False
    kind = not conf.get('provider_kind')
    if kind:
        conf['provider_kind'] = 'local'
    if not got[1]:
        return kind
    variants = got[1]
    level = next((lvl for lvl, i in variants.items() if i == conf.get('model')), None)
    conf['model'], conf['model_variants'] = got[0], variants
    if level:
        conf['effort'] = level
    elif keep_level and not conf.get('effort'):
        conf['effort'] = 'medium'
    return True


def apply_entry(conf, entry, spec):
    """A catalog entry's own facts into a brain's config, in place, replacing whatever the previous brain left.

    The one normalization `agent model`, `agent connect` and a delegate child's brain share: a second copy in
    delegate.py kept the parent's `max_tokens` and never read the entry's output cap or effort levels, so a child
    asked its provider for its parent's maximum (#382 review, Growth), and the copy in `agent model` had already
    drifted from this one (#384 review, P1 Growth). The entry's window is not copied for a local server on this
    machine: that one is asked live (model.context_size).
    """
    from .model import LOOPBACK, remember_prices
    if conf.pop('max_tokens_auto', None):
        conf.pop('max_tokens', None)      # the previous brain's catalog maximum, not one the owner set
    for k in ('relay', 'prices', 'context', 'context_cap', 'thinking', 'model_variants', 'efforts', 'vision'):
        conf.pop(k, None)                 # (the previous brain's facts, not this one's)
    if spec.get('relay'):
        conf['relay'] = True
    if entry.get('prices'):
        conf['prices'] = entry['prices']
        remember_prices(entry['id'], entry['prices'])   # a catalog model is metered like a built-in one
    live = (spec.get('kind') == 'local' and not spec.get('relay')
            and urllib.parse.urlsplit(spec.get('endpoint') or '').hostname in LOOPBACK)
    if entry.get('context') and not live:
        conf['context'] = int(entry['context'])
    if entry.get('vision'):
        conf['vision'] = True
    if entry.get('variants'):
        conf['model_variants'] = entry['variants']
    elif spec.get('kind') == 'local':
        # an entry from a catalog written before a local server grouped its ids: ask it (local_effort)
        local_effort(conf)
    if entry.get('efforts') and spec.get('kind') != 'anthropic':
        # both are facts the catalog states about the entry: an entry may carry its named levels (`efforts`) and its
        # server ids (`variants`) together, and the `elif` here dropped the levels silently whenever variants came
        # with them (#384 review P2). effort.line prefers variants when present, so writing both changes nothing
        # for a brain that has them and fixes one whose levels the `elif` had lost.
        conf['efforts'] = list(entry['efforts'])
    elif spec.get('kind') != 'anthropic' and not entry.get('variants') and spec.get('kind') != 'local':
        # the catalog's own answer, the empty one included: a plain OpenAI-compatible entry lists no levels, which
        # says this model takes no reasoning_effort. Leaving the key absent made effort.efforts fall through to the
        # card and effort.line end at `if cfg.get('effort')`, so the level a previous brain left survived /model,
        # showed up in /effort and went on the wire to a model that may refuse the field - and delegate._brain,
        # which starts from the parent's config and calls this same function, handed a child its parent's level.
        # The old `list(entry.get('efforts') or [])` wrote the empty list here; this restores that (#384 review P2).
        conf['efforts'] = []
    if spec.get('kind') == 'anthropic' and entry.get('thinking') == 'adaptive':
        conf['thinking'] = 'adaptive'
    if entry.get('max_output') and spec.get('kind') != 'local':
        # a paid brain bills what it writes: its catalog maximum (up to 64K); a local one's comes from its card
        conf['max_tokens'], conf['max_tokens_auto'] = min(int(entry['max_output']), 65536), True
    return conf


def refresh(home, config, opener=urllib.request.urlopen, only=None):
    """Ask every provider (or `only` one) for its models; keep a failed provider's last entries, marked stale."""
    cat = load(home)
    old = {}
    for m in cat.get('models', []):
        old.setdefault(m['provider'], []).append(m)
    status, models = dict(cat.get('providers') or {}), []
    for name, spec in providers(config).items():
        if only and name != only:
            models += old.get(name, [])
            continue
        try:
            got = discover(name, spec, opener)
            models += got
            status[name] = dict(kind=spec.get('kind'), ok=True, models=len(got), at=time.time())
        except (OSError, ValueError, KeyError, urllib.error.HTTPError) as e:
            models += [dict(m, stale=True) for m in old.get(name, [])]
            status[name] = dict(kind=spec.get('kind'), ok=False, error=f'{type(e).__name__}: {str(e)[:200]}',
                                at=time.time())
    cat = dict(updated=time.time(), providers=status, models=models)
    from .store import atomic_json
    atomic_json(path(home), cat)   # (a temp file per writer: two windows refreshing at once both wrote models.tmp)
    return cat


def find(cat, model, provider=None):
    """The entry for a model id, or for one of its aliases when no id matches (a provider/id form picks the provider),
    or None."""
    if provider is None and '/' in model:
        head, rest = model.split('/', 1)
        if head in (cat.get('providers') or {}):
            provider, model = head, rest
    ours = [m for m in cat.get('models', []) if provider is None or m['provider'] == provider]
    hits = [m for m in ours if m['id'] == model] or [m for m in ours if model in (m.get('aliases') or ())]
    return hits[0] if len(hits) == 1 else None if not hits else \
        (_ for _ in ()).throw(ValueError(f'{model} is served by {", ".join(h["provider"] for h in hits)}: '
                                         'name the provider (provider/model)'))


def model_vision(home, cfg, ask=True):
    """Whether cfg's model takes images, by the catalog: home's models.json, else (ask) one short question to cfg's own
    endpoint, since a new home has no catalog yet (agent init). Only a loopback endpoint is asked: the local server or
    the owner's key relay, which every paid brain goes through. Unknown is no."""
    import urllib.parse
    from .model import LOOPBACK
    try:
        entry = find(load(home), cfg['model'], cfg.get('provider'))
    except ValueError:
        entry = None
    if entry is None and ask and urllib.parse.urlsplit(cfg.get('endpoint') or '').hostname in LOOPBACK:
        kind = cfg.get('provider_kind') or ('anthropic' if cfg.get('api') == 'anthropic' else 'auto')
        try:
            listed = discover('init', dict(kind=kind, endpoint=cfg['endpoint']),
                              lambda req, timeout=None: urllib.request.urlopen(req, timeout=3))
            entry = next((m for m in listed if m['id'] == cfg['model']), None)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, urllib.error.HTTPError):
            entry = None
    return bool(entry and entry.get('vision'))
