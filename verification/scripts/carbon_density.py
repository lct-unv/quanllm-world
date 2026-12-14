"""Exact finite-pool verification cost for uniform subsets and random tie breaking."""
from pathlib import Path
from math import comb
from itertools import combinations,permutations
import csv,json,hashlib,functools
import numpy as np
D=Path(__file__).resolve().parents[1]/'outputs/carbon_pool_scale'
O=D/'density';O.mkdir(exist_ok=True)
def read(f):return json.loads((D/f).read_bytes())
S={}
for name,m in zip(['4B','8B','14B'],['carbon4b','carbon8b','surrogate']):
 a=np.array(read(m+'/scores.json'))
 assert len(a)==7163 and np.isfinite(a).all()
 S[name]=a
p=read('nonempty.json')
@functools.lru_cache(None)
def before(P,k,lower,tied):
 # Average over the rank of a failing item relative to tied positives.
 return sum(comb(lower+j,k) for j in range(tied+1))/((tied+1)*comb(P,k))
def rate(pos,neg,k):
 return sum(before(len(pos),k,int(np.searchsorted(pos,x)),int(np.searchsorted(pos,x,'right')-np.searchsorted(pos,x))) for x in neg)/len(neg)
# Check the tie formula against exhaustive ordered subsets.
for k in [1,2,3]:
 pos=[1,2,2];neg=[0,1,2,3];s=pos+neg
 costs=[]
 for order in permutations(range(7),k+2):
  if sum(i<3 for i in order)==k:costs.append(next(j for j,i in enumerate(sorted(order,key=lambda i:-s[i])) if i<3))
 assert np.isclose(np.mean(costs),2*rate(pos,neg,k))
def write(name,rows):
 with (O/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
names=['random',*S]
sizes=[2,4,8,16,32,64]
groups=[];detail=[]
for r in read('truth.json'):
 d=dict(zip(r['index'],r['passed']))
 assert len(d)==len(set(zip(r['index'],r['passed'])))
 d={i:y for i,y in d.items() if p[i]}
 good=[i for i in d if d[i]];bad=[i for i in d if not d[i]]
 P,F=len(good),len(bad)
 groups.append((P,F))
 rates={k:[rate(np.sort(a[good]),a[bad],k) for a in S.values()] for k in range(1,min(P,64)+1)} if F else {}
 for n in sizes:
  if n>P+F:continue
  for k in range(max(0,n-F),min(n,P)+1):
   prob=comb(P,k)*comb(F,n-k)/comb(P+F,n)
   v=[n]*4 if k==0 else [(n+1)/(k+1)]+[1+(n-k)*q for q in rates.get(k,[0]*3)]
   detail.append([len(groups)-1,n,k,prob,*v])
A=np.array(detail);G=np.array(groups);T,N,K,W=A[:,:4].T;T=T.astype(int);C=A[:,4:]
B=np.random.default_rng(71).multinomial(len(G),np.ones(len(G))/len(G),size=10000)
def stats(mask,weights):
 t=T[mask];w=weights[mask];cost=C[mask]
 agg=np.zeros((len(G),5));np.add.at(agg,t,np.column_stack([w,cost*w[:,None]]))
 a=agg.sum(0);z=B@agg;z=z[z[:,0]>0]
 row=dict(tasks=len(set(t)),mass=a[0],effective_tasks=a[0]**2/sum(agg[:,0]**2),random=a[1]/a[0])
 for j,name in enumerate(S,2):
  lo,hi=np.percentile(100*(1-z[:,j]/z[:,1]),[2.5,97.5])
  row.update({name:a[j]/a[0],name+'_saved':100*(1-a[j]/a[1]),name+'_lo':lo,name+'_hi':hi})
 for j in [2,3]:
  lo,hi=np.percentile(100*(z[:,j]-z[:,4])/z[:,1],[2.5,97.5])
  row.update({'14B_minus_'+names[j-1]+'_lo_pp':lo,'14B_minus_'+names[j-1]+'_hi_pp':hi})
 return row
rows=[]
bins=[('0',K==0),('0-6.25',(K>0)&(16*K<=N)),('6.25-12.5',(16*K>N)&(8*K<=N)),('12.5-25',(8*K>N)&(4*K<=N)),('25-50',(4*K>N)&(2*K<=N)),('50-100',(2*K>N)&(K<N)),('100',K==N),('solvable',K>0),('all',K>=0)]
for n in sizes:
 for label,m in bins:
  mask=(N==n)&(G[T].sum(1)>=64)&m
  if mask.any():rows.append(dict(n=n,bin_pct=label,**stats(mask,W)))
 assert np.isclose(rows[-1]['mass'],65)
write('natural',rows)
rows=[]
for cohort,ns,ds in [('available',sizes,[]),('matched32',[8,16,32],[8,4,2]),('matched64',[16,32,64],[16,8,4]),('one_pass',sizes,[])]:
 for n in ns:
  for k in (range(1,n) if cohort=='available' else [n//d for d in ds] if ds else [1]):
   m=(N==n)&(K==k)
   if cohort!='available':m&=(G[T,0]>=(max(ns)//min(ds) if ds else 1))&(G[T,1]>=(max(ns)-max(ns)//max(ds) if ds else 63))
   if m.any():rows.append(dict(cohort=cohort,n=n,k=k,density=k/n,**stats(m,np.ones_like(W))))
write('controlled',rows)
for f in ['natural','controlled']:
 for r in csv.DictReader(open(O/(f+'.csv'))):
  if f=='natural' and r['n'] not in ('32','64') and r['bin_pct']!='solvable':continue
  if r.get('cohort')=='available':continue
  print(r.get('cohort',''),r['n'],r.get('k',r.get('bin_pct')),r['tasks'],*[round(float(r[x]),1) for x in ['effective_tasks','random','4B_saved','8B_saved','14B_saved','14B_lo','14B_hi']])
# Paired contrasts on the same 16 tasks, with equal weight for each task.
def paired(n,k):
 m=(N==n)&(K==k)&(G[T,0]>=16)&(G[T,1]>=28)
 return 100*(1-C[m,1:]/C[m,:1])
draw=np.random.default_rng(71).integers(16,size=(10000,16))
contrasts=[]
for name,z in [('N32_density12.5_vs_50',paired(32,4)-paired(32,16)),('density12.5_N32_vs_N8',paired(32,4)-paired(8,1))]:
 for j,m in enumerate(S):
  lo,hi=np.percentile(z[draw,j].mean(1),[2.5,97.5])
  contrasts.append(dict(comparison=name,model=m,pp=z[:,j].mean(),low=lo,high=hi))
write('contrasts',contrasts)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
fig,axes=plt.subplots(2,3,figsize=(11,6.7),gridspec_kw={'height_ratios':[5,3]})
fig.subplots_adjust(left=.13,right=.92,top=.82,bottom=.14,wspace=.14,hspace=.66)
fig.text(.015,.947,'Verification savings by pool size and fraction of correct candidates',weight='bold',fontsize=16)
fig.text(.015,.899,'a    Uniform subsets of distinct programs   /   65 problems, conditional on each cell',fontsize=11)
fig.text(.015,.441,'b    Fixed composition   /   the same 16 problems in every cell',fontsize=11)
for i in range(2):
 ns=[4,8,16,32,64] if not i else [8,16,32]
 labels=['(0, 6.25%]','(6.25, 12.5%]','(12.5, 25%]','(25, 50%]','(50, 100%)'] if not i else ['12.5%','25%','50%']
 for j,m in enumerate(S):
  ax=axes[i,j];data=np.full((len(labels),len(ns)),np.nan)
  for r in csv.DictReader(open(O/('controlled.csv' if i else 'natural.csv'))):
   n=int(r['n'])
   if n not in ns:continue
   if i:
    if r['cohort']!='matched32':continue
    h=[.125,.25,.5].index(float(r['density']))
   else:
    if r['bin_pct'] not in [x[0] for x in bins[1:6]]:continue
    h=[x[0] for x in bins[1:6]].index(r['bin_pct'])
   data[h,ns.index(n)]=float(r[m+'_saved'])
  im=ax.imshow(data,vmin=0,vmax=80,cmap='Blues',aspect='auto')
  ax.set_facecolor('#ecedef')
  for (y,x),v in np.ndenumerate(data):
   ax.text(x,y,'n/a' if np.isnan(v) else f'{v:.1f}',ha='center',va='center',color='white' if v>46 else '#263849' if v==v else '#88949b',fontsize=10)
  ax.set_xticks(range(len(ns)),ns);ax.set_yticks(range(len(labels)),labels if j==0 else ['']*len(labels))
  ax.tick_params(length=0,pad=5);ax.spines[:].set_visible(False)
  ax.set_title('Carbon-'+m,fontsize=11,weight='bold')
  if i:ax.set_xlabel('Candidates per problem')
fig.colorbar(im,cax=fig.add_axes([.94,.14,.012,.68])).set_label('Full checks saved vs random order (%)')
fig.text(.015,.023,'n/a = impossible composition. Pools with zero or all candidates correct save 0%. Ranking time excluded.',fontsize=9)
for ext in ['pdf','png']:fig.savefig(O/('density.'+ext),dpi=170,bbox_inches='tight')
