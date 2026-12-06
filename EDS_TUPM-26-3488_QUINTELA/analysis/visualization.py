from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy.stats import skew

ROOT = Path(__file__).resolve().parents[1]
COLS = ['generated_tokens','context_length_tokens','batch_size','tpot_ms','tokens_per_sec']
GROUPS = ['Batch 1-8','Batch 16+']
LABELS = ['Output tokens','Context tokens','Batch size','TPOT (ms)','Throughput (tokens/s)']

class ResearchAnalytics:
    def __init__(self, df):
        self.df = df.copy()
        if not set(COLS + ['workload_group','run_id']).issubset(df.columns):
            raise ValueError('Missing analysis columns')
        if not np.isfinite(df[COLS]).all().all() or any(sum(df.workload_group == g)<2 for g in GROUPS):
            raise ValueError('Invalid or insufficient analysis data')
        self.tables = ROOT/'outputs/tables'
        self.static = ROOT/'outputs/static'
        self.animations = ROOT/'outputs/animations'
        for p in (self.tables,self.static,self.animations): p.mkdir(parents=True,exist_ok=True)

    def distribution(self):
        rows, flags = [], []
        for group, part in [('All',self.df)] + list(self.df.groupby('workload_group')):
            for col in COLS:
                x = part[col].to_numpy(float)
                q1,q3 = np.percentile(x,[25,75]); iqr=q3-q1
                lo,hi=q1-1.5*iqr,q3+1.5*iqr
                mask=(x<lo)|(x>hi)
                rows.append(dict(group=group,variable=col,n=len(x),mean=x.mean(),median=np.median(x),std=x.std(ddof=1),variance=x.var(ddof=1),skewness=skew(x,bias=False) if len(x)>2 and np.ptp(x)>0 else np.nan,minimum=x.min(),maximum=x.max(),q1=q1,q3=q3,iqr=iqr,lower_fence=lo,upper_fence=hi,flagged=int(mask.sum())))
                flags.extend(dict(group=group,variable=col,run_id=int(i),value=v) for i,v in zip(part.run_id[mask],x[mask]))
        result=pd.DataFrame(rows); result.to_csv(self.tables/'distribution.csv',index=False)
        pd.DataFrame(flags,columns=['group','variable','run_id','value']).to_csv(self.tables/'outlier_flags.csv',index=False)
        return result

    def correlations(self):
        rows=[]
        for group, part in [('All',self.df)] + list(self.df.groupby('workload_group')):
            for i,x in enumerate(COLS):
                for y in COLS[i+1:]:
                    a,b=part[x].to_numpy(float),part[y].to_numpy(float)
                    r=np.corrcoef(a,b)[0,1] if np.ptp(a)>0 and np.ptp(b)>0 else np.nan
                    rows.append(dict(group=group,x=x,y=y,n=len(a),pearson_r=r))
        result=pd.DataFrame(rows); result.to_csv(self.tables/'correlations.csv',index=False)
        return result

    def static_graphs(self):
        d=self.df
        def save(fig,name):
            fig.text(.5,.01,'Published simulated telemetry | vLLM / H100 SXM | n='+str(len(d)),ha='center',fontsize=9)
            fig.tight_layout(rect=(0,.04,1,1)); fig.savefig(self.static/name,dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,5))
        for g,p in d.groupby('workload_group'):
            a=p.groupby('context_length_tokens').tokens_per_sec.median(); ax.plot(a.index,a.values,marker='o',label=g)
        ax.set(xscale='log',xlabel='Context length (tokens, log scale)',ylabel='Median throughput (tokens/s)',title='Throughput across context lengths'); ax.legend(); save(fig,'01_context_line.png')
        fig,ax=plt.subplots(figsize=(8,5))
        for g,p in d.groupby('workload_group'): ax.scatter(p.generated_tokens,p.tpot_ms,s=10,alpha=.4,label=g)
        ax.set(xlabel='Generated tokens',ylabel='Average TPOT (ms)',title='Output length versus average token latency'); ax.legend(); save(fig,'02_output_scatter.png')
        fig,ax=plt.subplots(figsize=(8,5)); ax.boxplot([d.loc[d.workload_group==g,'tokens_per_sec'] for g in GROUPS],tick_labels=GROUPS)
        ax.set(ylabel='Throughput (tokens/s)',title='Throughput distribution by workload'); save(fig,'03_workload_box.png')

    def animated_graphs(self):
        d=self.df
        def export(fig,frames,name,title,xlabel,ylabel,xrange,yrange):
            fig.frames=frames
            fig.update_layout(title=title+' (simulated telemetry)',xaxis=dict(title=xlabel,range=xrange),yaxis=dict(title=ylabel,range=yrange),updatemenus=[dict(type='buttons',buttons=[dict(label='Play',method='animate',args=[None,dict(frame=dict(duration=900,redraw=True),fromcurrent=True)]),dict(label='Pause',method='animate',args=[[None],dict(mode='immediate',frame=dict(duration=0,redraw=False),transition=dict(duration=0))])])],sliders=[dict(currentvalue=dict(prefix='Frame: '),steps=[dict(label=f.name,method='animate',args=[[f.name],dict(mode='immediate',frame=dict(duration=0,redraw=True))]) for f in frames])])
            fig.write_html(self.animations/name,include_plotlyjs=True,auto_play=False)
        contexts=sorted(d.context_length_tokens.unique())
        def traces(c):
            return [go.Scatter(x=p.generated_tokens,y=p.tokens_per_sec,mode='markers',name=g,text=['Run '+str(i) for i in p.run_id]) for g in GROUPS for p in [d[(d.context_length_tokens==c)&(d.workload_group==g)]]]
        frames=[go.Frame(name=str(c),data=traces(c)) for c in contexts]
        export(go.Figure(data=traces(contexts[0])),frames,'01_context_progression.html','Context-length categories','Generated tokens','Throughput (tokens/s)',[0,d.generated_tokens.max()*1.05],[0,d.tokens_per_sec.max()*1.05])
        batches=sorted(d.batch_size.unique()); models=sorted(d.model.unique())
        def bars(b):
            p=d[d.batch_size==b].groupby('model').tokens_per_sec.agg(['median','size']).reindex(models)
            return [go.Bar(x=models,y=p['median'],customdata=p['size'],hovertemplate='%{x}<br>Median: %{y:.2f}<br>n=%{customdata}<extra></extra>')]
        frames=[go.Frame(name=str(b),data=bars(b)) for b in batches]
        fig=go.Figure(data=bars(batches[0])); fig.update_layout(xaxis_tickangle=-45,margin=dict(b=200),height=650)
        export(fig,frames,'02_batch_comparison.html','Batch-size categories','Model','Median throughput (tokens/s)',[-.5,len(models)-.5],[0,d.tokens_per_sec.max()*1.05])

    def run(self):
        distribution=self.distribution(); correlations=self.correlations()
        self.static_graphs(); self.animated_graphs()
        return distribution,correlations
