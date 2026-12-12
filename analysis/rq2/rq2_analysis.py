"""RQ2 conditional means and 3-way direction proportions. Reference common.py metrics/summarize.
Video equal-weight among videos having >=1 mention; no zero imputation; no auxiliary analysis.
"""
from pathlib import Path
import hashlib,json,platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.cm import ScalarMappable
DIMS=['quality','authenticity','trust','immersion','social_concern']
DOM=['음악·아이돌','드라마','광고','캐릭터·오락','정보전달']
NAMES=['품질·완성도','진정성·감정적 수용','신뢰·수용 가능성','몰입·콘텐츠 경험','사회적 영향·대체 우려']
SHORT=['품질·완성도','진정성·감정적\n수용','신뢰·수용\n가능성','몰입·콘텐츠\n경험','사회적 영향·\n대체 우려']
MET=['mean_score','low_pct','mid_pct','high_pct']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def run(base):
    base=Path(base); out=base/'results'; figdir=base/'figures'; logs=base/'logs'; ref=base/'reference'
    for p in [out,figdir,logs]: p.mkdir(parents=True,exist_ok=True)
    src=base/'data/rq1_analysis_1250.csv'; gold=base/'data/gold_final_750_v1.csv'; manifest=json.loads((logs/'rq1_source_manifest.json').read_text())
    assert sha(src)==manifest['final_input_sha256'] and sha(gold)==manifest['gold_sha256']
    df=pd.read_csv(src); g=pd.read_csv(gold).set_index('comment_id'); h=df.set_index('comment_id').loc[g.index]
    assert len(df)==1250 and df.comment_id.is_unique and len(g)==750 and g.index.is_unique
    assert df.comment_type.eq('top_level').all() and df.groupby('video_id').size().eq(50).all()
    assert df.groupby('domain').video_id.nunique().eq(5).all() and set(df.domain)==set(DOM)
    assert df.label_source.value_counts().to_dict()=={'human':750,'llm':500}
    assert df.groupby(['video_id','label_source']).size().unstack().eq({'human':30,'llm':20}).all().all()
    assert df[DIMS].isin(range(6)).all().all() and df[DIMS].notna().all().all()
    pd.testing.assert_frame_equal(h[DIMS],g[DIMS],check_dtype=False)
    rows=[]
    for (dom,vid),v in df.groupby(['domain','video_id']):
        for dim in DIMS:
            s=v[dim]; q=s[s.gt(0)]; n=len(q); counts=[int(q.between(1,2).sum()),int(q.eq(3).sum()),int(q.between(4,5).sum())]
            assert sum(counts)==n
            rows.append(dict(domain=dom,video_id=vid,video_title=v.video_title.iloc[0],dimension=dim,n_comments=len(v),n_mentions=n,score_sum=int(q.sum()),low_count=counts[0],mid_count=counts[1],high_count=counts[2],mean_score=q.mean() if n else np.nan,low_pct=100*counts[0]/n if n else np.nan,mid_pct=100*counts[1]/n if n else np.nan,high_pct=100*counts[2]/n if n else np.nan))
    video=pd.DataFrame(rows)
    agg={c:(c,'sum') for c in ['n_comments','n_mentions','score_sum','low_count','mid_count','high_count']};agg.update({c:(c,'mean') for c in MET});agg.update(valid_videos=('mean_score','count'),total_videos=('video_id','nunique'))
    dom=video.groupby(['domain','dimension'],as_index=False).agg(**agg)
    assert len(video)==125 and len(dom)==25 and dom.total_videos.eq(5).all()
    assert video.loc[video.n_mentions.eq(0),MET].isna().all().all()
    assert np.allclose(dom.loc[dom.valid_videos.gt(0),['low_pct','mid_pct','high_pct']].sum(axis=1),100)
    assert dom.mean_score.dropna().between(1,5).all()
    rq1=pd.read_csv(ref/'RQ1_domain_mentions.csv'); merged=dom.merge(rq1,on=['domain','dimension'],validate='one_to_one');assert merged.n_mentions.eq(merged.mention_count).all()
    check=[]
    if (ref/'RQ2_summary_original.csv').is_file():
        # Same data and formula as original, verify independently computed domain values, not a new auxiliary analysis.
        orig=pd.read_csv(ref/'RQ2_summary_original.csv');orig=orig[orig.aggregation.eq('equal_video') & orig.key.isin(DOM)]
        for c,m in zip(MET,['mean_score','1-2','3','4-5']):
            z=dom.merge(orig[orig.metric.eq(m)],left_on=['domain','dimension'],right_on=['key','dimension'],validate='one_to_one')
            assert len(z)==25 and z.valid_videos_x.eq(z.valid_videos_y).all()
            delta=z[c]-(z.value if c=='mean_score' else 100*z.value);assert np.allclose(delta,0,equal_nan=True,atol=1e-10)
            check.append({'metric':c,'max_abs_diff':float(delta.abs().max())})
    video.to_csv(out/'RQ2_video.csv',index=False,encoding='utf-8-sig');dom.to_csv(out/'RQ2_domain.csv',index=False,encoding='utf-8-sig')
    def mat(c):return dom.pivot(index='domain',columns='dimension',values=c).reindex(index=DOM,columns=DIMS)
    for c in ['mean_score','n_mentions','valid_videos','low_pct','mid_pct','high_pct']:mat(c).to_csv(out/f'RQ2_{c}.csv',encoding='utf-8-sig',float_format='%.8f')
    fonts={f.name for f in font_manager.fontManager.ttflist}; font=next((f for f in ['NanumGothic','Noto Sans CJK KR','Malgun Gothic'] if f in fonts),None)
    if font:plt.rcParams['font.family']=font
    else: raise RuntimeError('Install a Korean font (NanumGothic) and restart runtime to reproduce figures.')
    plt.rcParams['axes.unicode_minus']=False
    # Heatmap: common 1–5 range, separate hues for different meaning; n and valid videos in each cell.
    fig,ax=plt.subplots(figsize=(10.7,5.7)); norm=colors.Normalize(1,5); maps=[plt.cm.Blues]*4+[plt.cm.Oranges]; means=mat('mean_score'); ns=mat('n_mentions'); vs=mat('valid_videos')
    for i in range(5):
        for j in range(5):
            v=means.iloc[i,j]; n=int(ns.iloc[i,j]); k=int(vs.iloc[i,j]); col=maps[j](norm(v)) if np.isfinite(v) else '#e5e7eb'; ax.add_patch(plt.Rectangle((j-.49,i-.49),.98,.98,color=col,ec='none') if False else plt.Rectangle((j-.49,i-.49),.98,.98,facecolor=col,edgecolor='white',lw=1))
            light=np.isfinite(v) and (0.2126*col[0]+.7152*col[1]+.0722*col[2]<.51); tc='white' if light else '#172b42'
            ax.text(j,i-.12,f'{v:.2f}' if np.isfinite(v) else 'N/A',ha='center',va='center',fontsize=15,color=tc,fontweight='bold');ax.text(j,i+.22,f'n={n} · {k}/5편',ha='center',va='center',fontsize=9,color=tc)
    ax.set(xlim=(-.5,4.5),ylim=(4.5,-.5));ax.set_xticks(range(5),SHORT,fontsize=10);ax.xaxis.tick_top();ax.set_yticks(range(5),DOM,fontsize=11);ax.tick_params(length=0,pad=9)
    for s in ax.spines.values():s.set_visible(False)
    fig.suptitle('RQ2. 분야별 조건부 평가 평균',fontsize=17,fontweight='bold',y=.98);fig.subplots_adjust(left=.14,right=.97,bottom=.21,top=.78)
    for j,(c,label) in enumerate([(plt.cm.Blues,'평가 방향: 부정(1) → 긍정(5)'),(plt.cm.Oranges,'사회적 우려: 낮음(1) → 높음(5)')]):
        cax=fig.add_axes([.17+j*.42,.103,.30,.025]); cb=fig.colorbar(ScalarMappable(norm=norm,cmap=c),cax=cax,orientation='horizontal',ticks=[1,2,3,4,5]);cb.outline.set_visible(False);cb.ax.tick_params(labelsize=9);cb.set_label(label,fontsize=9)
    fig.text(.5,.012,'0점 제외 · n = 언급 댓글 수 · 편 = 유효 영상 수 · 유효 영상 동일 가중 평균',ha='center',fontsize=10,color='#465569')
    fig.savefig(figdir/'RQ2_mean_heatmap.png',dpi=200,facecolor='white');plt.close(fig)
    # 5 panels, one per dimension, same field order. Percentages are video-averaged, not pooled.
    fig,axes=plt.subplots(5,1,figsize=(10.5,12.8),sharex=True); pal=['#c66c66','#aeb4bf','#4d927f']; social=['#f4d4a7','#b7b9bf','#b85c24']
    for j,ax in enumerate(axes):
        z=dom[dom.dimension.eq(DIMS[j])].set_index('domain').reindex(DOM); cols=social if j==4 else pal; left=np.zeros(5); yy=np.arange(5)
        for c,color in zip(['low_pct','mid_pct','high_pct'],cols):
            vals=z[c].fillna(0).to_numpy();ax.barh(yy,vals,left=left,color=color,height=.70,edgecolor='white',linewidth=.5)
            for i,v in enumerate(vals):
                if v>=7:ax.text(left[i]+v/2,i,f'{v:.1f}%',ha='center',va='center',fontsize=10,color='#263343' if color in [cols[1],social[0]] else 'white',fontweight='medium')
            left+=vals
        for i,(n,k) in enumerate(zip(z.n_mentions,z.valid_videos)):ax.text(102,i,f'n={n} · {k}/5편' if n else 'N/A',ha='left',va='center',fontsize=9,color='#465569',clip_on=False)
        ax.set_title(NAMES[j],loc='left',fontsize=12,fontweight='bold',pad=6);ax.set_yticks(yy,DOM,fontsize=10);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.tick_params(length=0);[s.set_visible(False) for s in ax.spines.values()]
        if j==4:ax.legend([Patch(fc=c) for c in cols],['낮은 우려(1~2)','중립·혼재·유보(3)','높은 우려(4~5)'],loc='upper center',bbox_to_anchor=(.5,-.28),ncol=3,frameon=False,fontsize=9)
    fig.suptitle('RQ2. 수용 차원별 평가 방향 분포',fontsize=17,fontweight='bold',y=.985);fig.legend([Patch(fc=c) for c in pal],['부정(1~2)','중립·혼재·유보(3)','긍정(4~5)'],loc='upper center',bbox_to_anchor=(.5,.958),ncol=3,frameon=False,fontsize=11);fig.subplots_adjust(left=.16,right=.82,top=.91,bottom=.075,hspace=.55);fig.text(.5,.012,'언급 댓글만 포함 · 영상별 비율 산출 후 유효 영상 동일 가중 평균 · n 및 유효 영상 수 표시',ha='center',fontsize=10,color='#465569');fig.savefig(figdir/'RQ2_direction.png',dpi=190,facecolor='white');plt.close(fig)
    log={'status':'PASS','source_sha256':sha(src),'gold_sha256':sha(gold),'source_manifest_match':True,'n':len(df),'human':750,'llm':500,'dimensions':5,'video_rows':len(video),'domain_rows':len(dom),'no_mentions_video_cells':int(video.n_mentions.eq(0).sum()),'rq1_counts_match_all_25':True,'direction_sum_check':True,'original_summary_crosscheck':check,'aggregation':'equal valid video, 0 excluded, NA if no mentions','python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'matplotlib':matplotlib.__version__,'font':font,'additional_analysis':'none; reference comparison for arithmetic verification only'}
    (logs/'rq2_run.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf-8');print(dom[['domain','dimension','mean_score','n_mentions','valid_videos','low_pct','mid_pct','high_pct']].to_string(index=False,float_format=lambda v:f'{v:.4f}'));print(json.dumps(log,ensure_ascii=False));return dom
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[1]);run(a.parse_args().base)
