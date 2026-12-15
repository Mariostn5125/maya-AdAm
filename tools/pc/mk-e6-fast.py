# 2026-12-13 (Claude): writes the config of the tuned DeepSeek slot from the E6 config.
# Usage: python mk-e6-fast.py v0|v1|v2|<spec>
#   v0 = the E6 settings unchanged, v1 = both GPUs with --tp 1 (layer split), v2 = both GPUs with --tp 2 (tensor parallel)
#   <spec> (M-041): parts joined by '-': g0 | g1 | g01 (GPUs), tp1 | tp2, r<MiB> (--reserve-mib), ve<F> (--vram-experts),
#   fork (the exe of Z:\Maya\maya-fork, upstream 1.2.16 base), x<ENV>~<val> (any env var), A<flag>~<val> (any --flag value, e.g. Athreads~off, Adspark~auto),
#   st<GB> (env DS4_STORE_GB, ignored with --ssd-cache auto), sr<GB> (env DS4_STORE_ROOM_GB, default 12), cs (env DS4_CPU_STATS=1), sp<a>_<b> (env DS4_SPLIT=a,b layers per GPU), e.g. g01-tp1-r2048
import json, sys
src = r'Z:\Maya\project-maya-1170\maya-ds4-abiray-rp-e6.json'; dst = r'Z:\Maya\project-maya-1170\maya-ds4-abiray-rp-e6-fast.json'
c = json.load(open(src, encoding='utf-8-sig')); v = sys.argv[1]; a = c['args']
c['model_name'] = 'deepseek-v4.1-flash-abiray-e6-fast'
c['log'] = r'Z:\Maya\project-maya-1170\maya-ds4-abiray-rp-e6-fast.log'
def setflag(name, val):
    if name in a: a[a.index(name) + 1] = val
    else: a.extend([name, val])
spec = {'v0': '', 'v1': 'g01-tp1', 'v2': 'g01-tp2'}.get(v, v)
for p in [x for x in spec.split('-') if x]:
    if p == 'g01': c['gpu'] = [0, 1]
    elif p == 'fork': c['exe'] = r'Z:\Maya\maya-fork\build\maya-ds4.exe'
    elif p == 'g0': c['gpu'] = [0]
    elif p == 'g1': c['gpu'] = [1]
    elif p.startswith('tp'): setflag('--tp', p[2:])
    elif p.startswith('st'): c.setdefault('env', {})['DS4_STORE_GB'] = p[2:]
    elif p.startswith('sr'): c.setdefault('env', {})['DS4_STORE_ROOM_GB'] = p[2:]
    elif p == 'cs': c.setdefault('env', {})['DS4_CPU_STATS'] = '1'
    elif p.startswith('sp'): c.setdefault('env', {})['DS4_SPLIT'] = p[2:].replace('_', ',')
    elif p.startswith('x') and '~' in p: n, val = p[1:].split('~', 1); c.setdefault('env', {})[n] = val
    elif p.startswith('A') and '~' in p: n, val = p[1:].split('~', 1); setflag('--' + n, val)
    elif p.startswith('ve'): setflag('--vram-experts', p[2:])
    elif p.startswith('r'): setflag('--reserve-mib', p[1:])
    else: raise SystemExit('unknown part ' + p)
if len(sys.argv) > 2: c['exe'] = sys.argv[2]   # M-041: other engine build, e.g. Z:\\Maya\\maya-fork\\build\\maya-ds4.exe
c['note'] = '2026-12-13 Claude: E6 tuned for 125 GB RAM and the RTX 3080 as second GPU, variant ' + v + '. Results: /root/model-lab-hw/ds-tune.log on CT171.'
c.pop('note_tuning', None)
json.dump(c, open(dst, 'w', encoding='utf-8'), indent=1); print('wrote', v, 'gpu', c.get('gpu'), 'args', ' '.join(a[a.index('--tp'):]), 'env', c.get('env'))
