"""Exact finite-pool verification cost for uniform subsets and random tie breaking."""
from pathlib import Path
from math import comb
from itertools import combinations,permutations
import csv,json,hashlib,functools
import numpy as np
D=Path(__file__).resolve().parents[1]/'outputs/carbon_pool_scale'
O=D/'normalized';O.mkdir(exist_ok=True)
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
# Each row contains a task, subset size, number passing, probability and four expected ranks.
# Normalize totals by avoidable failures. A zero-pass pool costs n under every policy.
@functools.lru_cache(None)
def boot(n):
 return np.random.default_rng(71).multinomial(n,np.ones(n)/n,size=10000)
def stats(mask,w):
 a=np.zeros((len(G),5))
 v=C[mask]
 cap=v[:,0]-1
 np.add.at(a,T[mask],np.column_stack((w[mask],w[mask]*cap,w[mask,None]*(v[:,:1]-v[:,1:]))))
 a=a[a[:,0]>0]
 mass,h,*gain=a.sum(0)
 z=boot(len(a))@a
 eta=100*np.array(gain)/h
 draws=100*z[:,2:]/z[:,1,None]
 row=dict(tasks=len(a),effective_by_headroom=h*h/sum(a[:,1]**2),random=1+h/mass)
 for j,m in enumerate(S):
  lo,hi=np.percentile(draws[:,j],[2.5,97.5])
  row.update({m+'_checks':1+(h-gain[j])/mass,m:eta[j],m+'_lo':lo,m+'_hi':hi})
 for u,v in [(2,0),(2,1),(0,1)]:
  lo,hi=np.percentile(draws[:,u]-draws[:,v],[2.5,97.5])
  tag=list(S)[u]+'_minus_'+list(S)[v]
  row.update({tag:eta[u]-eta[v],tag+'_lo':lo,tag+'_hi':hi})
 return row,draws
natural=[]
for n in sizes:
 for label,m in [('0-6.25',16*K<=N),('6.25-12.5',(16*K>N)&(8*K<=N)),('12.5-25',(8*K>N)&(4*K<=N)),('25-50',(4*K>N)&(2*K<=N)),('50-100',2*K>N),('mixed',K>0)]:
  ix=(N==n)&(G[T].sum(1)>=64)&m&(K>0)&(K<N)
  if ix.any():natural.append(dict(n=n,bin_pct=label,**stats(ix,W)[0]))
write('natural',natural)
ctrl=[];store={}
for cohort,ns,ds in [('available',sizes,[]),('matched32',[8,16,32],[8,4,2]),('matched64',[16,32,64],[16,8,4]),('one_pass',sizes,[])]:
 for n in ns:
  for k in (range(1,n) if cohort=='available' else [n//d for d in ds] if ds else [1]):
   m=(N==n)&(K==k)
   if cohort!='available':m&=(G[T,0]>=(max(ns)//min(ds) if ds else 1))&(G[T,1]>=(max(ns)-max(ns)//max(ds) if ds else 63))
   if not m.any():continue
   row,draws=stats(m,np.ones_like(W))
   ctrl.append(dict(cohort=cohort,n=n,k=k,density=k/n,**row))
   if cohort!='available':store[cohort,n,k]=(row,draws,T[m])
write('controlled',ctrl)
for m in S:assert np.ptp([r[m] for r in ctrl if r['cohort']=='one_pass'])<1e-9
for f,rows,keys in [('controlled',ctrl,['cohort','n','k']),('natural',natural,['n','bin_pct'])]:
 old={tuple(x[k] for k in keys):x for x in csv.DictReader(open(D/'density'/(f+'.csv')))}
 for r in rows:
  key=tuple(str(r[k]) for k in keys)
  o=old[key] if key[-1]!='mixed' else old[key[0],'solvable']
  for m in S:assert np.isclose(r[m],100*(float(o['random'])-float(o[m]))/(float(o['random'])-1))
contrasts=[]
for cohort,n0,n1,d in [('matched32',8,32,8),('matched64',16,64,16)]:
 for name,x,y in [('lower_density',(n1,n1//d),(n1,4*n1//d)),('larger_pool',(n1,n1//d),(n0,n0//d))]:
  a,u,i=store[cohort,*x];b,v,j=store[cohort,*y]
  assert np.array_equal(i,j)
  for col,m in enumerate(S):
   lo,hi=np.percentile(u[:,col]-v[:,col],[2.5,97.5])
   contrasts.append(dict(cohort=cohort,change=name,model=m,N1=x[0],K1=x[1],N0=y[0],K0=y[1],difference_pp=a[m]-b[m],lo=lo,hi=hi))
write('contrasts',contrasts)
for r in natural+ctrl:
 if r.get('cohort')=='available' or ('bin_pct' in r and r['bin_pct']!='mixed' and r['n']!=64):continue
 print(r.get('cohort',''),r['n'],r.get('bin_pct',r.get('k')),r['tasks'],*[round(r[x],1) for x in ['effective_by_headroom',*S,'14B_lo','14B_hi','14B_minus_4B_lo','14B_minus_4B_hi','14B_minus_8B_lo','14B_minus_8B_hi']])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'pdf.fonttype':42})
fig,ax=plt.subplots(2,3,figsize=(10,5.6))
fig.subplots_adjust(left=.087,right=.985,bottom=.125,top=.86,hspace=.63,wspace=.19)
fig.text(.012,.955,'a   Uniform subsets of distinct programs',weight='bold',fontsize=13)
fig.text(.012,.485,'b   Fixed composition on the same 16 problems',weight='bold',fontsize=13)
for j,m in enumerate(S):
 a,b=ax[:,j]
 for v in (a,b):
  v.spines[['right','top']].set_visible(False);v.set_axisbelow(True);v.grid(axis='y',color='#dddddd',lw=.6)
  v.set_ylim(0,105);v.set_yticks(range(0,101,25))
  if not j:v.set_ylabel('Avoidable runs saved (%)')
  else:v.set_yticklabels([])
  v.set_xlabel('Candidates per problem',labelpad=2)
 r=[x for x in natural if x['bin_pct']=='mixed']
 a.plot(range(6),[x[m] for x in r],color='#1e557e',marker='o',ms=4)
 a.fill_between(range(6),[x[m+'_lo'] for x in r],[x[m+'_hi'] for x in r],color='#dcebf5')
 a.set_xticks(range(6),sizes);a.set_title('Carbon-'+m+' (Ours)',fontsize=11)
 for d,c,marker in [(.125,'#1e557e','o'),(.25,'#6598b9','s'),(.5,'#555555','^')]:
  vals=[x[m] for x in ctrl if x['cohort']=='matched32' and x['density']==d]
  b.plot(range(3),vals,color=c,marker=marker,ms=5,label=f'{100*d:g}% passing')
 b.set_xticks(range(3),[8,16,32])
fig.legend(*ax[1,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
for ext in ['png','pdf']:fig.savefig(O/('efficiency.'+ext),dpi=190,bbox_inches='tight')
from PIL import Image
im=Image.open(O/'efficiency.png');im.thumbnail((770,450));im.save(O/'preview.png')
