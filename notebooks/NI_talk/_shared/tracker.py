"""Read NI_talk/AUTONOMOUS_TRACKER.md and SLURM, report each chapter block and the gate decisions.

A block is done when its `STATUS:` line says DONE and no queued / running SLURM job of the user has a name starting
with its `JOB_PREFIX`. Gates: `ch9_start` (Ch4 and Ch6 done) and `final` (Ch9 done).
Exit code: 0 always; `--gate ch9_start` / `--gate final` exits 0 if that gate is open, 1 if not (for scripts).

  python notebooks/NI_talk/_shared/tracker.py [--gate ch9_start|final]
"""
import argparse
import getpass
import re
import subprocess
import sys
from pathlib import Path

TRACKER = Path(__file__).resolve().parents[1] / 'AUTONOMOUS_TRACKER.md'
GATES = {'ch9_start': ['Ch4', 'Ch6'], 'final': ['Ch9']}


def blocks():
    out, cur = {}, None
    for line in TRACKER.read_text().splitlines():
        m = re.match(r'^## (Ch\d+)\b', line)
        if m:
            cur = out.setdefault(m[1], dict(status='?', updated='', prefix='', todo=0, ticked=0, notes=''))
            continue
        if cur is None:
            continue
        for key, field in (('STATUS:', 'status'), ('UPDATED:', 'updated'), ('JOB_PREFIX:', 'prefix')):
            if line.startswith(key):
                cur[field] = line[len(key):].strip().split()[0] if field != 'updated' else line[len(key):].strip()
        if re.match(r'^- \[[ x]\]', line):
            cur['todo'] += 1
            cur['ticked'] += line.startswith('- [x]')
        if line.startswith('Notes:'):
            cur['notes'] = line[len('Notes:'):].strip()
    return out


def live_jobs():
    try:
        q = subprocess.run(['squeue', '-h', '-u', getpass.getuser(), '-o', '%j|%T'], capture_output=True, text=True,
                           timeout=60).stdout
    except Exception as e:  # SLURM unavailable: be conservative, report unknown
        print(f'squeue failed ({e}); treating jobs as unknown')
        return None
    return [tuple(l.split('|')) for l in q.splitlines() if '|' in l]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gate', choices=list(GATES))
    a = ap.parse_args()
    b, jobs = blocks(), live_jobs()
    done = {}
    print(f'{"block":5s} {"STATUS":8s} {"criteria":9s} {"live jobs":10s} done  updated')
    for ch, d in b.items():
        n_live = None if jobs is None else sum(name.startswith(d['prefix']) for name, _ in jobs) if d['prefix'] else 0
        done[ch] = d['status'] == 'DONE' and n_live == 0
        print(f"{ch:5s} {d['status']:8s} {d['ticked']}/{d['todo']:<7d} {str(n_live):10s} {'yes' if done[ch] else 'no ':3s}"
              f"   {d['updated'][:40]}")
    for g, chs in GATES.items():
        print(f'gate {g}: {"OPEN" if all(done.get(c) for c in chs) else "closed"} (needs {" + ".join(chs)} done)')
    if a.gate:
        return 0 if all(done.get(c) for c in GATES[a.gate]) else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
