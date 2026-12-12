"""RQ1 only: reproduce mention prevalence using final human labels and prior LLM five dimensions.
Reference: common.py metric_counts (s.gt(0)); rq_quant.py heatmap.
No AI evaluation/stance labels are imported from the prior analysis.
"""
from pathlib import Path
import hashlib, json, platform
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

DIMS=['quality','authenticity','trust','immersion','social_concern']
DOMAINS=['음악·아이돌','드라마','광고','캐릭터·오락','정보전달']
KOREAN=['품질·완성도','진정성·감정적 수용','신뢰·수용 가능성','몰입·콘텐츠 경험','사회적 영향·대체 우려']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(base):
    base=Path(base)
    data=base/'data'; out=base/'results'; figdir=base/'figures'; logs=base/'logs'
    for d in (out,figdir,logs): d.mkdir(exist_ok=True,parents=True)
    goldpath=data/'gold_final_750_v1.csv'; workpath=data/'analysis_working_1250.csv'; refpath=data/'reference_analysis_input.csv'
    manifest=json.loads((logs/'freeze_manifest.json').read_text())
    assert sha(goldpath)==manifest['output_sha256']['gold_final_750_v1.csv'], 'Gold SHA mismatch'
    g=pd.read_csv(goldpath); w=pd.read_csv(workpath); r=pd.read_csv(refpath)
    for df, n in [(g,750),(w,1250),(r,1250)]:
        assert len(df)==n and df.comment_id.is_unique and df.comment_id.notna().all()
    assert set(w.comment_id)==set(r.comment_id)
    assert set(w.domain)==set(DOMAINS)
    assert w.comment_type.eq('top_level').all() and r.comment_type.eq('top_level').all()
    assert w.video_id.nunique()==25 and w.groupby('domain').video_id.nunique().eq(5).all()
    assert w.groupby('video_id').size().eq(50).all()
    assert w.groupby('video_id').popularity_rank.apply(lambda x:set(x)==set(range(1,51))).all()
    a=w.set_index('comment_id'); b=r.set_index('comment_id').loc[a.index]; c=g.set_index('comment_id')
    for col in ['video_id','domain','comment_type','like_count','popularity_rank','video_title','comment_raw','comment_ko','language']:
        pd.testing.assert_series_equal(a[col],b[col],check_dtype=False)
    human=a.index.isin(c.index); assert human.sum()==750
    assert a.loc[human,'popularity_rank'].le(30).all() and a.loc[~human,'popularity_rank'].gt(30).all()
    assert b.loc[human,'label_source'].eq('human').all() and b.loc[~human,'label_source'].eq('llm').all()
    assert a.loc[human].groupby('video_id').size().eq(30).all()
    for col in DIMS+['ai_evaluation','ai_stance']:
        pd.testing.assert_series_equal(a.loc[human,col],c.loc[a.index[human],col],check_dtype=False)
    for col in DIMS:
        pd.testing.assert_series_equal(c[col],b.loc[c.index,col],check_dtype=False)
        a.loc[~human,col]=b.loc[~human,col]
        assert a[col].notna().all() and a[col].isin(range(6)).all()
        a[col]=a[col].astype(int)
    assert a.loc[~human,['ai_evaluation','ai_stance']].isna().all().all()
    a.loc[~human,'label_source']='llm'; a.loc[~human,'analysis_status']='five_dimensions_ready_uv_pending'
    a['five_dimension_source']=np.where(human,'gold-v1-2026-11-26','prior_random_few_shot')
    final=a.reset_index(); final.to_csv(data/'rq1_analysis_1250.csv',index=False,encoding='utf-8-sig')
    # Original common.py logic: score > 0 is mention, denominator all comments.
    rows=[]
    for (domain,vid),v in final.groupby(['domain','video_id']):
        for dim in DIMS:
            count=int(v[dim].gt(0).sum()); n=len(v)
            rows.append(dict(domain=domain,video_id=vid,video_title=v.video_title.iloc[0],dimension=dim,mention_count=count,n_comments=n,mention_pct=100*count/n))
    video=pd.DataFrame(rows)
    summary=video.groupby(['domain','dimension'],as_index=False).agg(mention_count=('mention_count','sum'),n_comments=('n_comments','sum'),n_videos=('video_id','size'),mention_pct=('mention_pct','mean'))
    assert len(video)==125 and len(summary)==25 and summary.n_videos.eq(5).all() and summary.n_comments.eq(250).all()
    # Arithmetic cross-check, not a separate analysis: equal n implies exact equality.
    assert np.allclose(summary.mention_pct,100*summary.mention_count/summary.n_comments)
    assert summary.mention_count.sum()==int(final[DIMS].gt(0).sum().sum())
    video.to_csv(out/'RQ1_video_mentions.csv',index=False,encoding='utf-8-sig')
    summary.to_csv(out/'RQ1_domain_mentions.csv',index=False,encoding='utf-8-sig')
    mat=summary.pivot(index='domain',columns='dimension',values='mention_pct').reindex(index=DOMAINS,columns=DIMS)
    mat.to_csv(out/'RQ1_heatmap_values.csv',encoding='utf-8-sig',float_format='%.2f')
    # Fixed 0–100% scale, cell labels. Use Korean font when available; English fallback.
    fonts={f.name for f in font_manager.fontManager.ttflist}; ko=next((f for f in ['NanumGothic','NanumBarunGothic','Noto Sans CJK KR','NanumSquareRound','Malgun Gothic'] if f in fonts),None)
    if ko: plt.rcParams['font.family']=ko
    labels=['품질·완성도','진정성·감정적\n수용','신뢰·수용\n가능성','몰입·콘텐츠\n경험','사회적 영향·\n대체 우려'] if ko else ['Quality','Authenticity','Trust','Immersion','Social concern']
    names=DOMAINS if ko else ['Music / idol','Drama','Advertising','Character / ent.','Information']
    fig,ax=plt.subplots(figsize=(9.6,5.1)); im=ax.imshow(mat.values,aspect='auto',cmap='Blues',vmin=0,vmax=100)
    ax.set_xticks(range(5),labels,fontsize=10); ax.set_yticks(range(5),names,fontsize=11); ax.tick_params(length=0,pad=8)
    for i in range(5):
        for j in range(5):
            v=mat.iloc[i,j]; ax.text(j,i,f'{v:.1f}%',ha='center',va='center',color='white' if v>=57 else '#172B42',fontsize=13,fontweight='medium')
    ax.set_xticks(np.arange(-.5,5,1),minor=True); ax.set_yticks(np.arange(-.5,5,1),minor=True);ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',bottom=False,left=False)
    for spine in ax.spines.values():spine.set_visible(False)
    cb=fig.colorbar(im,ax=ax,shrink=.83,pad=.03,ticks=[0,25,50,75,100]);cb.ax.set_yticklabels(['0%','25%','50%','75%','100%']);cb.outline.set_visible(False)
    ax.set_title('RQ1. 분야별 수용 차원 언급률' if ko else 'RQ1. Mention prevalence by domain',fontsize=15,pad=16,fontweight='bold')
    fig.text(.5,.015,'영상별 50개 원댓글 · 분야별 5개 영상 동일 가중 · N = 1,250' if ko else '50 top-level comments per video; equal video weighting; N = 1,250',ha='center',fontsize=9,color='#56616E')
    fig.tight_layout(rect=(0,.055,1,1));fig.savefig(figdir/'RQ1_heatmap.png',dpi=200,facecolor='white');plt.close(fig)
    log={'status':'PASS','gold_sha256':sha(goldpath),'working_input_sha256':sha(workpath),'reference_input_sha256':sha(refpath),'final_input_sha256':sha(data/'rq1_analysis_1250.csv'),'n':1250,'human':750,'llm':500,'video_count':25,'videos_per_domain':5,'comments_per_video':50,'duplicate_ids':0,'top_level_only':True,'five_dimension_missing':0,'human_gold_five_dim_exact_match':True,'source_metadata_exact_match':True,'additional_uv_blank':True,'aggregate_arithmetic_check':True,'video_metrics':125,'domain_metrics':25,'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'matplotlib':matplotlib.__version__,'font':ko,'auxiliary_analysis':'none; pooled identity checked only for arithmetic verification'}
    (logs/'rq1_run.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf-8')
    print(mat.to_string(float_format=lambda x:f'{x:.1f}')); print(summary.to_string(index=False));print(json.dumps(log,ensure_ascii=False))
    return video,summary,mat
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--base',type=Path,default=Path(__file__).resolve().parents[1]); args=ap.parse_args();run(args.base)
