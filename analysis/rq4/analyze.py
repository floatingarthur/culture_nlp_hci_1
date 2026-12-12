import os
import pandas as pd, numpy as np, hashlib, json, pathlib
from io import BytesIO
ROOT=pathlib.Path(os.environ['HCI_RUN_DIR'])
raw=(ROOT/'data/input_1250.csv').read_bytes()
all_comments=pd.read_csv(BytesIO(raw),keep_default_na=False)
d=all_comments; domains=['음악·아이돌','드라마','광고','캐릭터·오락','정보전달']; dims=['quality','authenticity','trust','immersion','social_concern']; names=['품질·완성도','진정성·감정적 수용','신뢰·수용 가능성','몰입·콘텐츠 경험','사회적 영향·대체 우려']; st=['긍정','중립 및 혼재','부정']; keys=['pos','mix','neg']; rows=['low','mid','high']; threshold=.5; tol=1e-10
assert len(d)==1250 and d.comment_id.is_unique and d.video_id.nunique()==25 and (d.groupby('video_id').size()==50).all() and (d.groupby('domain').size()==250).all() and (d.groupby('video_id').popularity_rank.apply(lambda x:sorted(x)==list(range(1,51)))).all()
assert d.comment_type.eq('top_level').all() and d[dims].isin(range(6)).all().all() and d.label_source.value_counts().to_dict()=={'human':750,'llm':500}
assert (d.ai_evaluation.eq('있음')==d.ai_stance.isin(st)).all() and (d.label_source.eq('human')==d.popularity_rank.le(30)).all()
d=d[d.ai_evaluation.eq('있음')].copy()
def majority(p):
 if not np.isfinite(p).all(): return '없음'
 return st[int(np.argmax(p))] if max(p)>threshold+tol else '과반 없음'
def stats(g,dim,r):
 scores={'low':[1,2],'mid':[3],'high':[4,5]}[r]; z=g[g[dim].isin(scores)]; n=len(z); k=z.video_id.nunique(); c=z.ai_stance.value_counts().reindex(st,fill_value=0).to_numpy(); a=pd.crosstab(z.video_id,z.ai_stance).reindex(columns=st,fill_value=0); v=a.div(a.sum(axis=1),axis=0); p=v.mean().to_numpy(); pool=c/n if n else np.full(3,np.nan); conc=a.sum(axis=1).max()/n if n else np.nan
 # same-video reference: all U=yes within eligible videos, not independent, includes row
 b=pd.crosstab(g[g.video_id.isin(a.index)].video_id,g[g.video_id.isin(a.index)].ai_stance).reindex(columns=st,fill_value=0); base=b.div(b.sum(axis=1),axis=0).mean().to_numpy();
 return dict(n=n,k=k,c=c,p=p,pool=pool,base=base,conc=conc,maj=majority(p),poolmaj=majority(pool),z=z,v=v)
def desc(dim,r,maj):
 if maj=='없음':return '자료 없음'
 if maj in ['중립 및 혼재','과반 없음'] or r=='mid':return '복합/중간' if r!='mid' else '중간 평가'
 expect='긍정' if (r=='low' if dim=='social_concern' else r=='high') else '부정'
 return '일치' if maj==expect else '불일치' # for social, compatibility only, not valence equivalence

def sign(x):return np.nan if not np.isfinite(x) else (1 if x>tol else -1 if x< -tol else 0)
records=[]; comparisons=[]; sens=[]; evidence=[]; video=[]
for dom in domains:
 g=d[d.domain.eq(dom)]; vids=g.video_id.unique(); all_vids=all_comments.loc[lambda x:x.domain.eq(dom),'video_id'].unique()
 for dim,name in zip(dims,names):
  sets={'combined':g,'human':g[g.label_source.eq('human')],**{'loo:'+v:g[g.video_id.ne(v)] for v in all_vids}}
  rr={m:{r:stats(gg,dim,r) for r in rows} for m,gg in sets.items()}
  for r in rows:
   a=rr['combined'][r]; h=rr['human'][r]; loo=[v[r] for m,v in rr.items() if m.startswith('loo:')]; valid=[x for x in loo if x['n']]; typ=desc(dim,r,a['maj']); support=a['n']>=5 and a['k']>=2; concentrated=bool(a['n'] and a['conc']>=.8-tol); human_support=h['n']>=5 and h['k']>=2
   robust=bool(support and not concentrated and human_support and a['maj']==a['poolmaj']==h['maj'] and len(valid)==5 and all(x['maj']==a['maj'] for x in valid))
   level='없음' if not a['n'] else '근거 제한' if not support or concentrated else '일관' if robust else '민감/인간근거 제한'
   rec=dict(domain=dom,dimension=dim,dimension_ko=name,direction=r,n=a['n'],k=a['k'],max_video_share=a['conc'],majority=a['maj'],type=typ,support=support,concentrated=concentrated,robust=robust,level=level,pooled_majority=a['poolmaj'],human_n=h['n'],human_k=h['k'],human_majority=h['maj'],loo_valid=len(valid),loo_same=sum(x['maj']==a['maj'] for x in valid),loo_majorities='|'.join(x['maj'] for x in loo))
   for j,key in enumerate(keys):rec.update({key+'_count':int(a['c'][j]),key+'_equal':a['p'][j],key+'_pooled':a['pool'][j],key+'_human':h['p'][j],key+'_baseline':a['base'][j],key+'_vs_baseline':a['p'][j]-a['base'][j]})
   records.append(rec)
   for mode,dd in rr.items():
    x=dd[r]; sens.append(dict(domain=dom,dimension=dim,direction=r,mode=mode,n=x['n'],k=x['k'],majority=x['maj'],**{key:x['p'][j] for j,key in enumerate(keys)}))
   for v,sub in a['z'].groupby('video_id'):
    cnt=sub.ai_stance.value_counts().reindex(st,fill_value=0);video.append(dict(domain=dom,dimension=dim,direction=r,video_id=v,video_title=sub.video_title.iloc[0],n=len(sub),**{key:int(cnt[s]) for key,s in zip(keys,st)}))
   for _,x in a['z'].iterrows():evidence.append(dict(domain=dom,dimension=dim,direction=r,score=x[dim],stance=x.ai_stance,video_id=x.video_id,video_title=x.video_title,comment_id=x.comment_id,rank=x.popularity_rank,source=x.label_source,comment_raw=x.comment_raw,comment_ko=x.comment_ko))
  # Compare actual opposite-end rows; use favored direction (high for first 4, low for social) minus unfavored.
  def contrast(x):
   f,u=(x['low'],x['high']) if dim=='social_concern' else (x['high'],x['low']);
   delta=f['p']-u['p']; dp=f['pool']-u['pool']; paired=f['v'].index.intersection(u['v'].index); vd=f['v'].loc[paired]-u['v'].loc[paired];
   return delta,dp,len(paired),vd.mean().to_numpy(),f,u,vd
  a,ap,kp,pair,f,u,vd=contrast(rr['combined']); hh,_,hk,hpair,hf,hu,hvd=contrast(rr['human']); lo=[contrast(v) for m,v in rr.items() if m.startswith('loo:')]; lvalid=[z for z in lo if np.isfinite(z[0][0])]; both=all(x['n']>=5 and x['k']>=2 and x['conc']<.8-tol for x in [f,u]); stable=bool(both and all(x['n']>=5 and x['k']>=2 for x in [hf,hu]) and len(lvalid)==5 and sign(a[0])!=0 and sign(a[2])!=0 and all(sign(z[0])==sign(a[0]) and sign(z[2])==sign(a[2]) for z in [ap,hh]+[v[0] for v in lvalid])); paired_consistency=bool(kp>=2 and sign(pair[0])==sign(a[0]) and sign(pair[2])==sign(a[2]))
  comparisons.append(dict(domain=dom,dimension=dim,dimension_ko=name,favored_row='low' if dim=='social_concern' else 'high',favored_n=f['n'],unfavored_n=u['n'],favored_k=f['k'],unfavored_k=u['k'],both_supported=both,delta_pos=a[0],delta_neg=a[2],delta_mix=a[1],pooled_delta_pos=ap[0],pooled_delta_neg=ap[2],human_delta_pos=hh[0],human_delta_neg=hh[2],loo_valid=len(lvalid),loo_pos_min=min([x[0][0] for x in lvalid],default=np.nan),loo_pos_max=max([x[0][0] for x in lvalid],default=np.nan),loo_neg_min=min([x[0][2] for x in lvalid],default=np.nan),loo_neg_max=max([x[0][2] for x in lvalid],default=np.nan),stable_both=stable,paired_k=kp,paired_delta_pos=pair[0],paired_delta_neg=pair[2],paired_consistency=paired_consistency,human_paired_k=hk,human_paired_delta_pos=hpair[0],human_paired_delta_neg=hpair[2]))
R=pd.DataFrame(records); C=pd.DataFrame(comparisons); S=pd.DataFrame(sens); E=pd.DataFrame(evidence); V=pd.DataFrame(video)
assert len(R)==75 and len(C)==25 and R.n.sum()==len(E)==int(d[dims].gt(0).sum().sum()) and (R[['pos_count','mix_count','neg_count']].sum(axis=1)==R.n).all();assert np.allclose(R.loc[R.n>0,['pos_equal','mix_equal','neg_equal']].sum(axis=1),1); assert len(S)==525
for name,x in [('direction_rows',R),('direction_contrasts',C),('direction_sensitivity',S),('direction_video_counts',V),('direction_evidence',E)]:x.to_csv(ROOT/'results'/f'{name}.csv',index=False,encoding='utf-8-sig')
log=dict(input_sha256=hashlib.sha256(raw).hexdigest(),comments=1250,U_yes=len(d),pairs=len(E),rows=len(R),extreme_rows=50,mid_rows=25,classification='strict majority >50%; support n>=5 k>=2; concentration >=80%; consistent majority additionally human n>=5 k>=2, pooled+human+all 5 leave-one-video-out majorities same; descriptive post-hoc thresholds',checks='ID, ranks, label ranges and provenance, U/V logic, counts and probability sums')
(ROOT/'logs'/'validation.json').write_text(json.dumps(log,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(log,ensure_ascii=False));print(R[['domain','dimension','direction','n','k','max_video_share','majority','type','level','human_n','human_k','human_majority','loo_same','pos_equal','mix_equal','neg_equal','pos_baseline','neg_baseline']].round(3).to_string(index=False));print('\nCONTRAST\n',C.round(3).to_string(index=False))
# Audit opposite-direction observations without dropping mixed/neutral from primary denominators.
q=E[E.direction!='mid'].copy(); q=q[((q.dimension!='social_concern') & (((q.direction=='high')&(q.stance=='부정'))|((q.direction=='low')&(q.stance=='긍정'))))|((q.dimension=='social_concern') & (((q.direction=='high')&(q.stance=='긍정'))|((q.direction=='low')&(q.stance=='부정'))))];q.to_csv(ROOT/'results'/'discordant_cases.csv',index=False,encoding='utf-8-sig')
x=R[R.direction!='mid']; scenarios=[]
for cutoff in [.5,.6,2/3]:
 for min_n,min_k,conc in [(5,2,.8),(10,2,.8),(5,3,.8)]:
  eligible=x[(x.n>=min_n)&(x.k>=min_k)&(x.max_video_share<conc-tol)]; m=eligible[['pos_equal','mix_equal','neg_equal']].max(axis=1)>cutoff+tol
  scenarios.append(dict(majority_cutoff=cutoff,min_n=min_n,min_k=min_k,max_video_share_exclusive=conc,eligible=len(eligible),aligned=int((m&eligible.type.eq('일치')).sum()),opposite=int((m&eligible.type.eq('불일치')).sum())))
pd.DataFrame(scenarios).to_csv(ROOT/'results'/'threshold_sensitivity.csv',index=False,encoding='utf-8-sig')
