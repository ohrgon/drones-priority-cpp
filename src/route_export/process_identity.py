"""Read Linux process identity without invoking commands or inspecting results."""
from __future__ import annotations
import os
from pathlib import Path


def process_info(pid):
    pid=int(pid)
    if pid<=1:raise RuntimeError('PID must be greater than 1.')
    p=Path('/proc')/str(pid)
    try:
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        info=dict(pid=pid,uid=p.stat().st_uid,state=fields[0],start_ticks=int(fields[19]))
        if info['state']=='Z':
            info.update(cmdline=[],cwd='',children=[]);return info
        info['cmdline']=[x.decode(errors='surrogateescape') for x in (p/'cmdline').read_bytes().split(b'\0') if x]
        info['cwd']=str((p/'cwd').resolve(strict=True))
        child_file=p/'task'/str(pid)/'children'
        if child_file.exists():info['children']=[int(x) for x in child_file.read_text().split()]
        else:
            # Some Linux proc mounts omit the children extension. The PPID in
            # stat is sufficient and avoids treating an existing process as gone.
            info['children']=[]
            for candidate in Path('/proc').iterdir():
                if not candidate.name.isdigit():continue
                try:
                    child_stat=(candidate/'stat').read_text().rsplit(')',1)[1].split()
                    if int(child_stat[1])==pid and child_stat[0]!='Z':info['children'].append(int(candidate.name))
                except (FileNotFoundError,ProcessLookupError):continue
        return info
    except (FileNotFoundError,ProcessLookupError):return None


def same_instance(info,expected):
    return bool(info and info.get('state')!='Z' and info['pid']==expected['pid']
        and info['start_ticks']==expected['start_ticks'] and info['cmdline']==expected['cmdline']
        and info['cwd']==expected['cwd'] and info['uid']==expected['uid'])


def package_processes(root,package_names,output_names=()):
    """Processes of this account with exact suite-local package/output paths."""
    root=Path(root).resolve();prefixes=tuple(str(root/n)+'/' for n in (*package_names,*output_names))
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=os.getuid():continue
            argv=[x.decode(errors='surrogateescape') for x in (p/'cmdline').read_bytes().split(b'\0') if x]
            if not any(arg.startswith(prefixes) for arg in argv):continue
            info=process_info(int(p.name))
            if info and info['state']!='Z':found.append(info)
        except (FileNotFoundError,ProcessLookupError):continue
    return sorted(found,key=lambda x:x['pid'])


def owned_flock_files(info,paths):
    """Require an actual FLOCK WRITE lock in this process's fdinfo for each path."""
    pid=info['pid'];expected={str(Path(p).resolve()):False for p in paths}
    for f in (Path('/proc')/str(pid)/'fd').iterdir():
        try:
            target=str(f.resolve(strict=True))
            if target not in expected:continue
            lines=(Path('/proc')/str(pid)/'fdinfo'/f.name).read_text().splitlines()
            if any(line.startswith('lock:') and 'FLOCK' in line and 'WRITE' in line for line in lines):expected[target]=True
        except (FileNotFoundError,ProcessLookupError):continue
    return expected
