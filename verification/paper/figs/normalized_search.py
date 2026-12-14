"""Plot raw and normalized first-pass search costs on the same archived pools."""
import csv
from fig3456_data import ROOT,OUT,plt,np,style,GRID,BLUE
D=ROOT/'outputs/carbon_pool_scale'
def rows(folder,name):
    with (D/folder/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
raw,norm=[[r for r in rows(f,'controlled') if r['cohort']=='one_pass'] for f in ('density','normalized')]
mix=[r for r in rows('normalized','natural') if r['bin_pct']=='mixed']
sizes=[2,4,8,16,32,64]
fig,axes=plt.subplots(1,3,figsize=(8.5,2.95))
fig.subplots_adjust(left=.072,bottom=.29,top=.86,right=.985,wspace=.19)
for i,ax in enumerate(axes):
    style(ax)
    ax.set(xticks=range(6),xticklabels=sizes,ylim=(0,94),yticks=range(0,91,20),xlabel='Programs per problem')
    ax.set_title(['(a) All runs, one pass','(b) Avoidable runs, one pass','(c) Avoidable runs, mixed pools'][i],fontsize=10)
    ax.grid(axis='y',color=GRID,lw=.55)
    if i==0:ax.set_ylabel('Share saved (%)')
    else:ax.tick_params(labelleft=False)
    data=[raw,norm,mix][i]
    assert [int(r['n']) for r in data]==sizes
    for j,m in enumerate(['4B','8B','14B']):
        v=[float(r[m+('_saved' if i==0 else '')]) for r in data]
        if i==1:assert np.ptp(v)<1e-8
        ax.plot(range(6),v,color=['#578db3','#34424d',BLUE][j],marker='osD'[j],ls=['--',':','-'][j],ms=4,lw=1.35,label='Carbon-'+m+' (Ours)')
        if i==2 and j==2:
            ax.fill_between(range(6),[float(r[m+'_lo']) for r in data],[float(r[m+'_hi']) for r in data],color='#d8e7f2',zorder=0)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=3,fontsize=9)
fig.savefig(ROOT/'paper/submission_nc/figure_normalized.pdf',bbox_inches='tight')
fig.savefig(OUT/'fig_normalized.png',dpi=300,bbox_inches='tight')
