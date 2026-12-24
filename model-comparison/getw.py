import json,os,sys,time,urllib.request as u
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
B='https://huggingface.co/'
def size(url): return int(u.urlopen(u.Request(url,method='HEAD'),timeout=30).headers['Content-Length'])
for repo in ('depth-anything/DA3-GIANT-1.1','yyfz233/Pi3X','facebook/map-anything'):
    d=Path('weights')/repo.split('/')[1]; d.mkdir(parents=True,exist_ok=True)
    for f in [s['rfilename'] for s in json.load(u.urlopen(B+'api/models/'+repo,timeout=30))['siblings']]:
        if not f.endswith(('.safetensors','.json')) : continue
        url=f'{B}{repo}/resolve/main/{f}'; n=size(url); p=d/f; p.parent.mkdir(exist_ok=True,parents=True)
        if p.exists() and p.stat().st_size==n and not (d/(f+'.part')).exists(): continue
        (d/(f+'.part')).touch(); open(p,'wb').truncate(n); t=time.time(); S=32<<20
        def part(a):
            for k in range(8):
                try:
                    b=u.urlopen(u.Request(url,headers={'Range':f'bytes={a}-{min(n,a+S)-1}'}),timeout=90).read()
                    assert len(b)==min(n,a+S)-a
                    with open(p,'r+b') as h: h.seek(a); h.write(b)
                    return
                except Exception as e: err=e; time.sleep(3+k*3)
            raise err
        with ThreadPoolExecutor(12) as ex: list(ex.map(part,range(0,n,S)))
        (d/(f+'.part')).unlink(); print('ok',repo,f,round(n/1e9,2),'GB',round(n/1e6/(time.time()-t),1),'MB/s',flush=True)
print('ALL WEIGHTS DONE')
