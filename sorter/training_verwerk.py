import csv, json, os, sys, shutil, datetime, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sorteer as S
ROOT=S.ROOT; RUN='training-20261204'
proef='--proef' in sys.argv
HOLD={'E03','G20'}   # Fairy Godmother: tegenstrijdige antwoorden
tj=json.load(open('training.json'))
orig={}
for r in tj['genre']: orig[r[0]]=r[1]
for r in tj['energie']: orig[r[0]]=r[1]
TR='00 Inbox/_Training'
ans=list(csv.DictReader(open(os.path.join(ROOT,TR,'training_antwoorden.csv'),encoding='utf-8-sig'),delimiter=';'))
def tdir(genre,en):
    full=os.path.join(ROOT,genre)
    tiers=sorted(d for d in os.listdir(full) if os.path.isdir(os.path.join(full,d)) and re.match(r'^\d',d))
    if not tiers: return genre
    e=int(en) if en else 1
    pick=[t for t in tiers if t.startswith(str(e))] or [tiers[-1] if e>len(tiers) else tiers[0]]
    return genre+'/'+pick[0]
rows=S.log_rows(); now=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
moved=same=0; done=set()
for a in ans:
    code=a['code']; fn=a['bestand']; o=orig.get(fn)
    sub='Genre' if code.startswith('G') else 'Energie'
    copy=f'{TR}/{sub}/{fn}'
    if code in HOLD: print('HOLD',code,fn); continue
    if o is None: print('?? geen origineel',fn); continue
    if o in done: print('al gedaan',o)
    else:
        nd=tdir(a['genre'],a['energie'])
        if os.path.dirname(o)==nd: same+=1; print('blijft  ',code,o)
        elif not os.path.exists(os.path.join(ROOT,o)): print('!! origineel weg',o)
        else:
            n=S.target(nd,os.path.basename(o)); print('VERPLAATS',code,o,'->',n)
            if not proef:
                os.makedirs(os.path.join(ROOT,nd),exist_ok=True); shutil.move(os.path.join(ROOT,o),os.path.join(ROOT,n))
                rows.append(dict(run=RUN,tijd=now,**{'oud pad':o,'nieuw pad':n},reden=f'training {code}: {a["genre"]} niveau {a["energie"]}'))
            moved+=1
        done.add(o)
    if not proef and os.path.exists(os.path.join(ROOT,copy)):
        n=S.target('_Dubbels (mag weg)/training-kopieën',fn); os.makedirs(os.path.join(ROOT,os.path.dirname(n)),exist_ok=True)
        shutil.move(os.path.join(ROOT,copy),os.path.join(ROOT,n))
        rows.append(dict(run=RUN,tijd=now,**{'oud pad':copy,'nieuw pad':n},reden=f'training-kopie {code}'))
if not proef: S.write_log(rows)
print('verplaatst',moved,'blijft',same)
