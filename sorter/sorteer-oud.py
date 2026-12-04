#!/usr/bin/env python3
"""DJ-inbox sorteerder.  Gebruik (vanuit device_bash):
  python3 sorteer.py analyse            -> analyseert '00 Inbox', schrijft inbox_analyse.csv
  python3 sorteer.py verplaats keuzes.csv -> keuzes.csv: pad;genre  (genre-codes hieronder)
  python3 sorteer.py undo [run-id]      -> zet een run terug (standaard de laatste)
  python3 sorteer.py runs               -> toont alle runs in het log
Genre-codes: F Feest, H House, T Techno, HG Hardgroove, A Acid, R Trance, U UKG,
             E Eurodance, D Downtempo & Trip-hop, C Classics, L Leftfield, S Sets, X Nakijken (onzeker)
             of een volledige mapnaam voor een nieuw genre, bv. '12 Reggae & Dub'
"""
import os,sys,csv,json,re,subprocess,datetime,collections
HERE=os.path.dirname(os.path.abspath(__file__))
ROOT=os.path.abspath(os.path.join(HERE,'..','..'))
INBOX=os.path.join(ROOT,'00 Inbox')
LOG=os.path.join(ROOT,'_verplaatslog.csv')
REF=json.load(open(os.path.join(HERE,'referentie.json'),encoding='utf-8'))
AUDIO={'.mp3','.wav','.flac','.m4a','.ogg','.opus','.aiff','.aif'}
G={'F':('01 Feest & Populair',['1 Opwarmen & Meezingers','2 Feest','3 Piek']),
'H':('02 House',['1 Chill & Deep','2 Groovy','3 Club & Piek']),
'T':('03 Techno',['1 Warm-up','2 Driving','3 Piek & Hard']),
'HG':('04 Hardgroove',[]),'A':('05 Acid',['1 Opbouw','2 Piek']),
'R':('06 Trance',['1 Deep & Hypnotisch','2 Main Floor','3 Piek']),
'U':('07 UK Garage & Bassline',['1 Rustig & Vocal','2 Bassline & Piek']),
'E':('08 Eurodance',['1 Opwarmer','2 Piek']),'C':('09 Classics 90s Rave & Trance',[]),
'L':('10 Leftfield & Breaks',[]),'D':('13 Downtempo & Trip-hop',['1 Chill & Ambient','2 Groove','3 Energiek']),'S':('11 Sets & Mixes',[]),'X':('00 Inbox/_Nakijken',[])}
SR=22050
def ensure_libs():
    try: import librosa
    except ImportError:
        subprocess.run([sys.executable,'-m','pip','install','-q','--break-system-packages','librosa'],check=True)
def clean(fn,artist=''):
    n,x=os.path.splitext(fn)
    m=re.match(r'^\d+-([^ ]+?)-([^ ]+)-[a-z0-9]+$',n)          # scene-naam 01-artiest-titel-groep
    if m and ' ' not in n:
        n=(m.group(1)+' - '+m.group(2)).replace('_',' ').title()
    n=re.sub(r'^\[\d{1,3}\]\s*','',n)                               # [02] Titel
    n=re.sub(r'^\d{1,2}-\d{1,3}\s+','',n)                            # 1-07 Titel (cd-track)
    n=re.sub(r'^(.+?) - .+? \d{1,3} - (.+)$',r'\1 - \2',n)           # Artiest - Album 01 - Titel
    n=re.sub(r'^(.+?) -\d+- (.+)$',r'\1 - \2',n)                    # artiest -09- titel
    n=re.sub(r'^(.+?) - [^-]+? - \d{1,3} - (.+)$',r'\1 - \2',n)       # Artiest - Album - 01 - Titel
    n=re.sub(r'^(.+?) - .+? CD \(\w\) - \d+ - (.+)$',r'\1 - \2',n)   # Artiest - Album CD (A) - 01 - Titel
    for p in [r'\[\s*free[^\]]*\]',r'\[spotify-downloader\.com\]',r'-?\s*www\.[^\s]+',r'official (lyrics )?(video|audio)',
              r'lyrics video',r'\s\(\d\)$',r'\[out now\]',r' - HD',r'_FINAL_MASTERED']:
        n=re.sub(p,'',n,flags=re.I)
    n=re.sub(r'^(\d{1,4}\s*[-._]\s*)+(?=\D)','',n);n=re.sub(r'^\d{1,3}\s+(?=[A-Za-z])','',n)
    n=n.replace('_',' ') if n.count('_')>=2 and ' ' not in n else n
    n=re.sub(r'\s{2,}',' ',n).strip(' -._')
    artist=re.split(r'\s*[;/]\s*',artist)[0] if artist else artist
    if artist and ' - ' not in n and artist.lower() not in n.lower(): n=artist.strip()+' - '+n
    return n+x.lower()
def norm(p):
    n=os.path.splitext(clean(os.path.basename(p)))[0].lower()
    n=re.sub(r'-[0-9a-f]{8}$','',n)                 # hash-suffix van downloads
    n=re.sub(r'\[[^\]]*\]','',n)                    # [label - datum]
    n=re.sub(r'\b(x|and|feat|ft|vs)\b|&|,','',n)    # artiest-scheidingstekens
    return re.sub(r'[^a-z0-9]','',n)
def probe(p):
    j=json.loads(subprocess.run(['ffprobe','-v','quiet','-print_format','json','-show_format',p],capture_output=True).stdout or '{}')
    fm=j.get('format',{});tg={k.lower():v for k,v in fm.get('tags',{}).items()}
    return float(fm.get('duration',0) or 0),int(fm.get('bit_rate',0) or 0)//1000,tg
def features(p,dur):
    import numpy as np,librosa
    st=max(0,min(dur*0.45,dur-70)) if dur>90 else 0
    raw=subprocess.run(['ffmpeg','-v','quiet','-ss',str(st),'-t','60','-i',p,'-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout
    y=np.frombuffer(raw,dtype=np.float32)
    if len(y)<SR*10: return None
    S=np.abs(librosa.stft(y,n_fft=2048,hop_length=512));rms=librosa.feature.rms(S=S)[0]
    oenv=librosa.onset.onset_strength(S=librosa.amplitude_to_db(S),sr=SR)
    H,P=librosa.decompose.hpss(S)
    return dict(loud=float(20*np.log10(np.mean(rms)+1e-9)),
        cent=float(np.mean(librosa.feature.spectral_centroid(S=S,sr=SR))),
        flat=float(np.mean(librosa.feature.spectral_flatness(S=S))),
        perc=float(P.sum()/(H.sum()+P.sum())),
        onr=len(librosa.onset.onset_detect(onset_envelope=oenv,sr=SR))/(len(y)/SR),
        bpm_est=float(librosa.feature.tempo(onset_envelope=librosa.onset.onset_strength(y=y,sr=SR),sr=SR,start_bpm=125)[0]))
def energy(f,bpm):
    z=lambda k,v:(v-REF['mean'][k])/REF['std'][k]
    return z('bpm',bpm)*1.0+z('loud',f['loud'])*1.0+z('onr',f['onr'])*0.6+z('cent',f['cent'])*0.4+z('flat',f['flat'])*0.5+z('perc',f['perc'])*0.3
def library_index():
    idx={}
    for dp,dn,fs in os.walk(ROOT):
        rel=os.path.relpath(dp,ROOT)
        if rel.startswith(('_','00 Inbox')): continue
        for f in fs:
            if os.path.splitext(f)[1].lower() in AUDIO: idx[norm(f)]=os.path.join(rel,f)
    return idx
def _one(p):
    rel=os.path.relpath(p,ROOT);dur,br,tg=probe(p)
    try: f=features(p,dur)
    except Exception: f=None
    tb=tg.get('tbpm') or tg.get('bpm')
    tb=tb if tb and float(tb or 0)>=40 else ''
    bpm=tb or (round(f['bpm_est'],1) if f else '')
    return [rel,tg.get('artist',''),tg.get('title',''),tg.get('genre',''),bpm,'tag' if tb else 'geschat',
            round(dur/60,1),br,'',json.dumps(f) if f else '']
def analyse():
    """Hervatbaar: draait max ~150 s per aanroep; opnieuw aanroepen tot 'KLAAR'."""
    ensure_libs();import time;from multiprocessing import Pool
    out_p=os.path.join(HERE,'inbox_analyse.csv');hdr=['pad','artiest','titel','genre_tag','bpm','bpm_bron','duur_min','kbps','dubbel_van','features']
    files=sorted(os.path.relpath(os.path.join(dp,f),ROOT) for dp,_,fs in os.walk(INBOX) if '_Nakijken' not in dp for f in fs if os.path.splitext(f)[1].lower() in AUDIO)
    have={}
    if os.path.exists(out_p):
        have={r['pad']:r for r in csv.DictReader(open(out_p,encoding='utf-8'))}
    have={k:v for k,v in have.items() if k in files}
    todo=[os.path.join(ROOT,f) for f in files if f not in have];t0=time.time()
    rows=[[v[h] for h in hdr] for v in have.values()]
    with Pool(2) as pool:
        for r in pool.imap_unordered(_one,todo):
            rows.append(r)
            if time.time()-t0>150: break
        pool.terminate()
    idx=library_index();seen={}
    for r in sorted(rows):
        k=norm(r[0]);r[8]=idx.get(k) or seen.get(k,'');seen.setdefault(k,r[0])
    w=csv.writer(open(out_p,'w',newline='',encoding='utf-8'));w.writerow(hdr);w.writerows(sorted(rows))
    left=len(files)-len(rows)
    print(f'{len(rows)}/{len(files)} geanalyseerd' + (f' - nog {left}, roep opnieuw aan' if left else ' - KLAAR'))
    if not left:
        for r in sorted(rows): print(' | '.join(str(x) for x in r[:9]))
def target(d,name):
    os.makedirs(os.path.join(ROOT,d),exist_ok=True);t=os.path.join(d,name);n,x=os.path.splitext(name);i=2
    while os.path.exists(os.path.join(ROOT,t)): t=os.path.join(d,f'{n} ({i}){x}');i+=1
    return t
def log_rows():
    if not os.path.exists(LOG): return []
    return list(csv.DictReader(open(LOG,encoding='utf-8-sig'),delimiter=';'))
def write_log(rows):
    w=csv.DictWriter(open(LOG,'w',newline='',encoding='utf-8-sig'),fieldnames=['run','tijd','oud pad','nieuw pad','reden'],delimiter=';')
    w.writeheader();w.writerows(rows)
def verplaats(keuzefile):
    an={r['pad']:r for r in csv.DictReader(open(os.path.join(HERE,'inbox_analyse.csv'),encoding='utf-8'))}
    run=datetime.datetime.now().strftime('inbox-%Y%m%d-%H%M%S');log=log_rows();n=0
    for row in csv.reader(open(keuzefile,encoding='utf-8'),delimiter=';'):
        if not row or row[0]=='pad': continue
        p=row[0];g=row[1].strip().upper() if row[1].strip().upper() in G else row[1].strip()
        g=next((k for k,v in G.items() if v[0]==g),g)   # volledige mapnaam van een bekend genre -> code
        a=an.get(p)
        if not a or not os.path.exists(os.path.join(ROOT,p)): print('overgeslagen',p);continue
        root,tiers=G[g] if g in G else (row[1].strip(),[]);reden=[f'genre {g}' if g in G else 'nieuwe map '+row[1].strip()]
        if a['dubbel_van']: dest='_Dubbels (mag weg)';reden=['dubbel van '+a['dubbel_van']]
        elif tiers and a['features']:
            f=json.loads(a['features']);bpm=float(a['bpm'] or 0)
            if bpm<40: bpm=f['bpm_est'];a['bpm_bron']='geschat'   # BPM-tag 0 of leeg -> schatting
            if a['bpm_bron']=='geschat' and g in ('T','R','E','A','HG') and bpm<110: bpm*=2
            if g=='D' and bpm>140: bpm/=2
            e=energy(f,bpm);cut=REF['cuts'][g]
            t=tiers[sum(e>=c for c in cut)];dest=root+'/'+t;reden.append(f'energie {e:.2f}, bpm {bpm:.0f}')
        else: dest=root
        if a['kbps'] and int(a['kbps'])<200 and p.lower().endswith('.mp3'): reden.append(f"lage kwaliteit {a['kbps']} kbps")
        t=target(dest,clean(os.path.basename(p),a['artiest']))
        try: os.rename(os.path.join(ROOT,p),os.path.join(ROOT,t));n+=1
        except OSError as e:
            print('NIET VERPLAATST (staat misschien open in een speler/Rekordbox):',p,'-',e);continue
        log.append({'run':run,'tijd':datetime.datetime.now().isoformat(timespec='seconds'),'oud pad':p,'nieuw pad':t,'reden':'; '.join(reden)})
        print(f'{p}  ->  {t}   ({"; ".join(reden)})');write_log(log)
    # niet-audio (covers e.d.) en lege submappen uit de inbox opruimen (verplaatsen, niet wissen)
    for dp,dn,fs in list(os.walk(INBOX)):
        if '_Nakijken' in dp: continue
        for f in fs:
            if os.path.splitext(f)[1].lower() in AUDIO: continue
            src=os.path.relpath(os.path.join(dp,f),ROOT);t=target(os.path.join('_Niet-muziek','inbox-extra',os.path.relpath(dp,INBOX)),f)
            os.rename(os.path.join(ROOT,src),os.path.join(ROOT,t))
            log.append({'run':run,'tijd':datetime.datetime.now().isoformat(timespec='seconds'),'oud pad':src,'nieuw pad':t,'reden':'geen muziek'})
    for d in os.listdir(INBOX):
        full=os.path.join(INBOX,d)
        if os.path.isdir(full) and d!='_Nakijken' and not any(fs for _,_,fs in os.walk(full)):
            t=target(os.path.join('_Niet-muziek','_lege oude mappen'),d);os.rename(full,os.path.join(ROOT,t))
            log.append({'run':run,'tijd':datetime.datetime.now().isoformat(timespec='seconds'),'oud pad':os.path.relpath(full,ROOT),'nieuw pad':t,'reden':'lege map'})
    write_log(log);print(f'{n} verplaatst. Run-id: {run}')
def undo(run=None):
    import time
    log=log_rows()
    if not log: print('leeg log');return
    run=run or log[-1]['run'];todo=[r for r in log if r['run']==run];done=set();n=0
    for i,r in reversed(list(enumerate(todo))):
        src=os.path.join(ROOT,r['nieuw pad']);dst=os.path.join(ROOT,r['oud pad'])
        if r['reden']=='lege map':           # map niet terugzetten, alleen opnieuw aanmaken
            os.makedirs(dst,exist_ok=True);done.add(i);continue
        if not os.path.exists(src): print('niet gevonden',r['nieuw pad']);continue
        if os.path.exists(dst): print('bestaat al',r['oud pad']);continue
        os.makedirs(os.path.dirname(dst) or ROOT,exist_ok=True)
        for poging in range(3):
            try: os.rename(src,dst);done.add(i);n+=1;break
            except OSError as e:
                if poging==2: print('MISLUKT',r['nieuw pad'],e)
                time.sleep(1)
    keep=[r for r in log if r['run']!=run]+[r for i,r in enumerate(todo) if i not in done]
    write_log(keep)
    left=len(todo)-len(done)
    print(f'{n} bestanden teruggezet (run {run})'+(f' - {left} niet gelukt, staan nog in het log' if left else ''))
def runs():
    c=collections.Counter(r['run'] for r in log_rows())
    for k,v in c.items(): print(k,v)
if __name__=='__main__':
    cmd=sys.argv[1] if len(sys.argv)>1 else ''
    if cmd=='analyse': analyse()
    elif cmd=='verplaats': verplaats(sys.argv[2])
    elif cmd=='undo': undo(sys.argv[2] if len(sys.argv)>2 else None)
    elif cmd=='runs': runs()
    else: print(__doc__)
