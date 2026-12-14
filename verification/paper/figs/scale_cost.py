"""Regenerate the scale, density and cost figures from the frozen analyses."""
import json,csv
from fig3456_data import ROOT,OUT,plt,np,style,GRID,BLUE,GRAY
from matplotlib.colors import LinearSegmentedColormap
base=ROOT/'outputs'
def read(f):return json.loads((base/f).read_bytes())
def finish(fig,key):
    fig.savefig(ROOT/'paper/submission_nc'/('figure_'+key+'.pdf'),bbox_inches='tight')
    fig.savefig(OUT/('fig_'+key+'.png'),dpi=300,bbox_inches='tight')
    plt.close(fig)
def grid(ax):
    style(ax);ax.grid(axis='y',color=GRID,lw=.55)
def legend(ax):
    ax.legend(frameon=False,fontsize=8,handlelength=1.7,borderaxespad=.2)
labels=['4B','8B','14B']
def series(i):
    return dict(color=['#578db3','#34424d',BLUE][i],marker=['o','s','D'][i],ls=['--',':','-'][i],ms=4,lw=1.4,label='Carbon-'+labels[i]+' (Ours)')
def rows(n):return list(csv.DictReader(open(base/'carbon_pool_scale/density'/(n+'.csv'))))
nat=rows('natural');ctrl=rows('controlled')
fig=plt.figure(figsize=(8.1,4.95),layout='constrained')
gs=fig.add_gridspec(2,6,height_ratios=[1.25,1],hspace=.065,wspace=.05)
a,b=[fig.add_subplot(gs[0,x:x+3]) for x in (0,3)]
ns=[2,4,8,16,32,64]
for ax in (a,b):grid(ax)
for i,m in enumerate(labels):
    r=[x for x in nat if x['bin_pct']=='solvable']
    a.plot(range(6),[float(x[m+'_saved']) for x in r],**series(i))
    r=[x for x in ctrl if x['cohort']=='matched32' and x['n']=='32']
    v=np.array([float(x[m+'_saved']) for x in r])
    errs=np.array([[float(x[m+tag]) for x in r] for tag in ['_lo','_hi']])
    b.errorbar(np.arange(3)+(i-1)*.07,v,yerr=abs(errs-v),capsize=2,**series(i))
a.set(xticks=range(6),xticklabels=ns,xlabel='Distinct programs per problem',ylabel='Verification runs saved (%)',ylim=(0,75),title='(a) Pools with a passing program')
legend(a)
b.set(xticks=range(3),xticklabels=['12.5','25','50'],xlabel='Passing programs (%)',ylabel='Verification runs saved (%)',ylim=(-10,80),title='(b) Fixed set of 16 problems, 32 programs')
b.axhline(0,color=GRAY,lw=.6)
cmap=LinearSegmentedColormap.from_list('ink',['#f6fafc','#90b9d5',BLUE])
for i,m in enumerate(labels):
    ax=fig.add_subplot(gs[1,2*i:2*i+2])
    z=np.array([[float(next(x for x in ctrl if x['cohort']=='matched32' and int(x['n'])==n and float(x['density'])==d)[m+'_saved']) for n in [8,16,32]] for d in [.125,.25,.5]])
    ax.imshow(z,cmap=cmap,vmin=0,vmax=65,aspect='auto')
    for (y,x),v in np.ndenumerate(z):
        ax.text(x,y,f'{v:.1f}%',ha='center',va='center',color='white' if v>45 else '#121c24')
    ax.set(xticks=range(3),xticklabels=[8,16,32],yticks=range(3),yticklabels=['12.5%','25%','50%'],title=f"({'cde'[i]}) Carbon-{m} (Ours)",xlabel='Programs per problem')
    if not i:ax.set_ylabel('Passing fraction')
    ax.tick_params(length=0);ax.spines[:].set_visible(False)
finish(fig,'density')
R=read('carbon_breakeven/results.json')
fig,(a,b)=plt.subplots(1,2,figsize=(8.1,2.95),layout='constrained')
for ax in [a,b]:grid(ax)
for i,raw in enumerate(R.values()):
    points=[raw[f'unique_nonempty/{n}/all'] for n in ns]
    a.plot(range(6),[x['break_even_seconds'] for x in points],**series(i))
    p=points[-1];x=np.array([0,5,10,15,20,25,30])
    b.plot(x,x*(p['uniform_checks']-p['carbon_checks'])-p['rank_seconds'],**series(i))
a.set(xticks=range(6),xticklabels=ns,xlabel='Distinct programs per problem',ylabel='Break-even time per run (s)',ylim=(0,10),title='(a) Cost of a complete verification')
legend(a)
b.set(xlabel='Assumed time per verification (s)',ylabel='Net time saved per problem (s)',title='(b) Net savings at 64 programs',ylim=(-14,55))
b.axhline(0,color=GRAY,lw=.7)
b.annotate('4B and 14B equal',xy=(17.3,23.55),xytext=(2,29),arrowprops=dict(arrowstyle='->',lw=.7),fontsize=9)
b.legend(loc='upper left',frameon=False,fontsize=8,handlelength=1.7,borderaxespad=.2)
finish(fig,'cost')
