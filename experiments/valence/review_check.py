"""Local companion audit. Reads prior reviewer artifacts as inert data."""
from pathlib import Path
import json, csv, hashlib, sys
import numpy as np
R=Path(sys.argv[1])
for s in (R/'logs/protocol.sha256').read_text().splitlines()[:8]:
 h,n=s.split()
 assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h
matches=0
for d in ['results','replication']:
 for f in (R.parent/'native'/d).glob('*'):
  if 'cost' in f.name: continue
  assert f.read_bytes()==(R/'repeat_exact'/d/f.name).read_bytes()
  matches+=1
print('Identical files',matches)
def rankauc(x,y):
 _,ix,n=np.unique(x,return_inverse=True,return_counts=True)
 return (((n.cumsum()-(n-1)/2)[ix][y]).mean()-(y.sum()+1)/2)/(~y).sum()
def fit(x,y,t):
 m=x.mean(1,keepdims=True); s=x.std(1,keepdims=True)+1e-9
 u=(x-m)/s
 a=b=np.zeros((len(x),1))
 for _ in range(25):
  p=1/(1+np.exp(-np.clip(a+b*u,-40,40)))
  w=p*(1-p); aa=w.mean(1,keepdims=True); ab=(u*w).mean(1,keepdims=True); bb=(w*u*u).mean(1,keepdims=True)+.01
  r=(p-y).mean(1,keepdims=True); v=((p-y)*u).mean(1,keepdims=True)+.01*b
  det=aa*bb-ab*ab
  a,b=a-(bb*r-ab*v)/det,b-(aa*v-ab*r)/det
 return a+b*(t-m)/s>0
def ceiling(x,y):
 return max(np.mean(y==(x>t)) for t in [-np.inf,*x])
x=np.array([1.,2.,3.,4.,5.,21.]); y=np.array([1,1,0,0,0,1],bool)
print('Counterexample',rankauc(x,y),ceiling(x,y),((x>x.mean())==y).mean())
out=[]
for d,split,seed in [('rep','test',4101),('new','final',4301)]:
 ref=json.load(open(R/'results'/('challenge_rep.json' if d=='rep' else 'challenge_new-final.json')))
 labs=json.load(open(R/f'data/{d}_labels.json'))
 for model in ref:
  allr=[json.loads(s) for s in open(R/f'scores/{model}_{d}.jsonl')]
  g={(r['id'],r['prompt']):r for r in allr}
  assert len(g)==len(allr)==7*len(labs)
  rng=np.random.default_rng(seed+1)
  def ids(k):return sorted({r['id'] for r in allr if r['split']==k})
  c,t=ids('cal'),ids(split)
  def lab(keys):return np.array([labs[i] for i in keys],bool)
  yc,yt=lab(c),lab(t)
  assert yc.sum()==48 and yt.sum()==160 and len(t)==320
  for key in ['neg','pos','neg2','neg3','irr1','irr2','label']:
   def raw(keys):return np.array([g[i,key]['a']-g[i,key]['b'] for i in keys])
   z,b=raw(t),raw(c)
   s=-1 if key.startswith('neg') else 1
   a=rankauc(z,yt); after=((s*z>s*b.mean())==yt).mean(); gain=after-((s*z>0)==yt).mean()
   v=ref[model][key]
   yes=sum(g[i,key]['top_label']==1 for i in t)
   assert np.allclose([a,after,gain,yes,ceiling(s*z,yt)],[v['raw_auc'],v['after'],v['gain'],v['top_first'],v['oracle_increasing']])
   row=dict(dataset=d,model=model,question=key,top_first=yes,raw_auc=a,after=after,gain=gain,ceiling=ceiling(s*z,yt),lr8='',below_native='')
   if key in ['neg','pos']:
    for k in [8,16,32,96]:
     i=np.array([np.r_[rng.choice(np.where(yc)[0],k//2,False),rng.choice(np.where(~yc)[0],k//2,False)] for _ in range(200)]) if k<96 else np.arange(96)[None]
     acc=(fit(b[i],yc[i],z)==yt).mean(1)
     diff=abs(acc.mean()-ref[model]['labeled_logistic_'+key][str(k)]['mean'])
     assert diff<.002,diff
     if k==8: row.update(lr8=acc.mean(),below_native=(acc<after-gain-1e-9).mean())
   out.append(row)
with open('review_recomputed.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
