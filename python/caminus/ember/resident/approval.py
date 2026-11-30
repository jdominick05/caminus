"""Bridge decisions serialize with withdrawal, across Python and the panel.

An executing claim commits a human decision before sudo starts. Interrupted
claims stay visible for inspection; they are never automatically executed again.

How long a question waits depends on whether its human is at the screen. The panel
stamps presence.json in the bridge folder on their keys and mouse ({"seen": the last
input, "back": the first input after a gap longer than AWAY_AFTER}); wait_left is the
rule, mirrored by the panel's countdown (questionLeft in panel/emberquestion.go).
"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time
import uuid

from .store import atomic_json


def check_id(rid):
    if not isinstance(rid,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}',rid):
        raise ValueError('invalid bridge request id')


def snapshot(bridge,rid):
    check_id(rid)
    raw=(Path(bridge)/'req'/(rid+'.json')).read_bytes()
    value=json.loads(raw)
    if not isinstance(value,dict):raise ValueError('bridge request is not an object')
    if value.get('id')!=rid:raise ValueError('bridge request id mismatch')
    return {**value,'_digest':hashlib.sha256(raw).hexdigest()}


@contextmanager
def locked(bridge,rid):
    check_id(rid)
    parent=Path(bridge)/'req'
    path=parent/(rid+'.lock')
    flags=os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK
    try:
        fd=os.open(path,flags|os.O_CREAT|os.O_EXCL,0o660)
    except FileExistsError:
        fd=os.open(path,flags)
    else:
        try:
            os.fchmod(fd,0o660)
            os.fchown(fd,-1,parent.stat().st_gid)
        except BaseException:
            os.close(fd);raise
    with os.fdopen(fd,'r+') as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):raise ValueError('bridge lock must be a regular file')
        deadline=time.monotonic()+5
        while True:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic()>=deadline:raise TimeoutError('bridge request is busy; try again')
                time.sleep(.01)
        yield


def response(bridge,rid):
    path=Path(bridge)/'res'/(rid+'.json')
    return json.loads(path.read_text()) if path.exists() else None


def write(bridge,rid,value):
    parent=Path(bridge)/'res'
    parent.mkdir(parents=True,exist_ok=True)
    atomic_json(parent/(rid+'.json'),value,mode=0o660,group=parent.stat().st_gid)


def pending_snapshot(bridge,request):
    rid=request['id']
    if response(bridge,rid) is not None:raise ValueError('request already answered, withdrawn or executing')
    current=snapshot(bridge,rid)
    if request.get('_digest') and current['_digest']!=request['_digest']:
        raise ValueError('request changed since it was reviewed; review it again')
    return current


def withdraw(bridge,rid,goal):
    with locked(bridge,rid):
        existing=response(bridge,rid)
        if existing is not None:return existing
        value=dict(id=rid,decision='withdrawn',goal=goal,rc=125,err='goal cancelled',ts=time.time())
        write(bridge,rid,value)
        return value


def settle(bridge,rid,goal,by,why,message=None):
    """End a pending request without an answer: `by` 'agent' (the model's withdraw tool) or 'owner' (a steer that
    settles it, `agent send --settle`). Its own decision, `settled`, not the cancel tombstone `withdrawn`: a runtime
    from before settling reads `withdrawn` as "cancel the goal and end its grants", and any other value as an invalid
    answer, which only ends the request. An answer or a running claim that got there first is returned instead, and
    {'decision': 'gone'} when the request file is no longer there (the resident timed it out). Never a yes. `message`:
    the inbox row of the owner's message that settles it, so the resident restates its note with that message."""
    with locked(bridge,rid):
        existing=response(bridge,rid)
        if existing is not None:return existing
        if not (Path(bridge)/'req'/(rid+'.json')).exists():return dict(id=rid,decision='gone')
        value=dict(id=rid,decision=SETTLED,goal=goal,by=by,rc=125,err=why,ts=time.time())
        if message is not None:value['message']=message
        write(bridge,rid,value)
        return value


SETTLED='settled'


def waiting(bridge,agent):
    """This agent's open requests, read from the bridge itself (a request file without its answer), oldest first:
    what `agent status` lists as waiting. A non-blocking request's action is done once the request is filed, so the
    actions table cannot say which are open. (Only this package's resident/ ships to the agent account: no
    ember/bridge.py there.)"""
    names={'question':'ask_user','root':'ask_root','github':'github_handoff'}
    keep=('kind','text','choices','recommended','approval','cmd','reason','summary','ts','expires')
    out=[]
    for path in sorted((Path(bridge)/'req').glob('*.json')):
        try:
            r=snapshot(bridge,path.stem)
            if r.get('agent')!=agent or response(bridge,path.stem) is not None:continue
        except (OSError,ValueError):
            continue    # (an id that is not one, a file gone or half-read: not a request that waits)
        out.append(dict(goal=r.get('goal'),name=names.get(r.get('kind') or 'root','ask_root'),bridge_id=r['id'],
                        **{k:r[k] for k in keep if k in r}))
    return sorted(out,key=lambda w:w.get('ts') or 0)


def answer(bridge,request,decision,actor,**fields):
    with locked(bridge,request['id']):
        pending_snapshot(bridge,request)
        value=dict(id=request['id'],decision=decision,approved_by=actor,ts=time.time(),**fields)
        write(bridge,request['id'],value)
        return value


def claim(bridge,request,decision,actor,command,grant=False):
    if decision not in ('approved','edited') or not isinstance(command,str) or not command.strip():
        raise ValueError('invalid root decision or command')
    with locked(bridge,request['id']):
        current=pending_snapshot(bridge,request)
        kind=current.get('kind','root')
        if kind not in ('root','github'):raise ValueError('only root requests and GitHub hand-offs can execute')
        if kind=='github':
            # a hand-off runs as the owner from its checked fields only; the command is their canonical form
            if decision!='approved' or command!=json.dumps(current.get('github'),sort_keys=True):
                raise ValueError('a GitHub hand-off is approved exactly as filed')
        elif decision=='approved' and command!=current.get('cmd'):raise ValueError('approved command changed')
        token=uuid.uuid4().hex
        value=dict(id=request['id'],decision='executing',claim=token,final_decision=decision,
                   approved_by=actor,cmd=command,ts=time.time())
        # A grant must survive into the final result: the resident reads it there.
        if grant or current.get('grant'):value['grant']=True
        write(bridge,request['id'],value)
        return token
        write(bridge,request['id'],value)
        return token


def finish(bridge,rid,token,rc,out='',err=''):
    with locked(bridge,rid):
        value=response(bridge,rid)
        if not value or value.get('decision')!='executing' or value.get('claim')!=token:
            raise ValueError('root execution claim no longer matches; inspect the audit log')
        value.update(decision=value.pop('final_decision'),rc=rc,out=out,err=err,ts=time.time())
        write(bridge,rid,value)
        return value


PRESENCE='presence.json'
AWAY_AFTER=300   # seconds without a key or the mouse in the panel before its human counts as away
SAID='said.json'   # in the agent's home: the owner's last message to it (agent send, the panel's composer too)


def presence(folder,name=PRESENCE):
    """(seen, back) from a presence stamp, or None when none has been written (unknown: a question then waits its
    plain question_timeout, as before the stamp existed). The panel's stamp is in the bridge."""
    try:
        value=json.loads((Path(folder)/name).read_text())
        seen=float(value['seen']);back=float(value.get('back') or 0)
    except (OSError,ValueError,TypeError,KeyError):
        return None
    return seen,back


LISTENING='listening.json'   # in the bridge: {agent: {ts, notify}} from each panel showing that session (emberbridge.go)
LISTENING_FRESH=180   # seconds: a panel restamps it every minute while it shows the session


def listening(bridge,agent,now=None):
    """(seconds since a panel last showed this agent's session, whether that panel's desktop notifications are on),
    or None when no panel has said so (none ran since the stamp existed, or one older than it): unknown, not nobody.
    Its own file: a runtime from before it reads presence.json, where a stamp with no input would read as away."""
    try:
        value=json.loads((Path(bridge)/LISTENING).read_text())[agent]
        seen,notify=float(value['ts']),value.get('notify') is True
    except (OSError,ValueError,TypeError,KeyError,AttributeError):
        return None
    return max(0.0,(time.time() if now is None else now)-seen),notify


def said_after(wait):
    """How long a message counts as its owner being there. A message is one input where the panel sees many, so it
    holds for a whole question_timeout: one steer from the CLI is enough for an open question's present wait."""
    return max(AWAY_AFTER,wait)


def stamp_said(home,wait,now=None):
    """Stamp the owner's message in the agent's home (the panel's input rule, presence.input in emberbridge.go,
    with said_after for the gap). The CLI runs as the agent: the bridge's presence.json is the panel's to write."""
    now=time.time() if now is None else now
    old=presence(home,SAID)
    back=now if old is None or now-old[0]>said_after(wait) else old[1]
    atomic_json(Path(home)/SAID,dict(seen=now,back=back))


def wait_left(ts,now,wait,away_max,seen_back,away_after=AWAY_AFTER,said=None):
    """(seconds left, away) for a question asked at ts. While its human is present it waits `wait` from when it was
    asked or from when they came back, whichever is later; while they are away nothing runs out but the cap,
    `away_max` from ts. Unknown presence (None) waits `wait` from ts. `said` is the owner's last message (the SAID
    stamp): present for said_after(wait) after it, so a CLI steer is presence too; an older one adds nothing (it is
    not away: the panel's stamp alone says that). With both fresh the later return counts: a panel return after a
    message restarts the wait as the panel's countdown (questionLeft, which knows only its own stamp) shows it, and
    a message after it only lengthens it. The one case that ends sooner than the panel shows: its stamp says away
    (no countdown) while a message is fresh."""
    cap=ts+away_max
    here=[s for s,after in ((seen_back,away_after),(said,said_after(wait))) if s is not None and now-s[0]<=after]
    if here:
        return min(max(ts,max(b for _,b in here))+wait,cap)-now,False
    if seen_back is None:
        return min(ts+wait,cap)-now,False   # (an old message says nothing: every goal starts with one)
    return cap-now,True
