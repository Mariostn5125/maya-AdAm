# 2026-12-13 (Claude, M-041): writes a Maya slot config from a base config and a spec. Usage: python mk-slot.py <base.json> <slot.json> <spec>
# spec parts joined by '-': base (unchanged), fork (exe from Z:\Maya\maya-fork\build, same file name), g0 | g1 | g01, tp1 | tp2,
#   r<MiB> (--reserve-mib), A<flag>~<val> (any --flag value), x<ENV>~<val> (any env var)
import json, os, sys
src, dst, v = sys.argv[1], sys.argv[2], sys.argv[3]
c = json.load(open(src, encoding='utf-8-sig')); a = c['args']
def setflag(name, val):
    if name in a: a[a.index(name) + 1] = val
    else: a.extend([name, val])
for p in [x for x in v.split('-') if x and x != 'base']:
    if p == 'fork': c['exe'] = os.path.join(r'Z:\Maya\maya-fork\build', os.path.basename(c['exe']))
    elif p == 'g01': c['gpu'] = [0, 1]
    elif p == 'g0': c['gpu'] = 0
    elif p == 'g1': c['gpu'] = 1
    elif p.startswith('tp'): setflag('--tp', p[2:])
    elif p.startswith('x') and '~' in p: n, val = p[1:].split('~', 1); c.setdefault('env', {})[n] = val
    elif p.startswith('A') and '~' in p: n, val = p[1:].split('~', 1); setflag('--' + n, val)
    elif p.startswith('r'): setflag('--reserve-mib', p[1:])
    else: raise SystemExit('unknown part ' + p)
c['note_m041'] = '2026-12-13 Claude M-041 variant ' + v + ' (base ' + src + ')'
json.dump(c, open(dst, 'w', encoding='utf-8'), indent=1); print('wrote', v, c['exe'], 'gpu', c.get('gpu'), ' '.join(a), 'env', c.get('env'))
