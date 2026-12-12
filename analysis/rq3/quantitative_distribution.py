import os
from pathlib import Path
import re, json, hashlib, platform, unicodedata
import pandas as pd, numpy as np
P=Path(os.environ['HCI_RUN_DIR']); D=P/'data'; R=P/'results'; F=P/'figures'
DOM=['음악·아이돌','드라마','광고','캐릭터·오락','정보전달']; U=['있음','없음','판단 불가']; V=['긍정','부정','중립 및 혼재']
d=pd.read_csv(D/'input_1250.csv',keep_default_na=False)
assert len(d)==1250 and d.comment_id.is_unique and d.video_id.nunique()==25 and d.groupby('video_id').size().eq(50).all() and d.groupby('domain').size().eq(250).all()
assert d.ai_evaluation.isin(U).all() and d.loc[d.ai_evaluation.eq('있음'),'ai_stance'].isin(V).all() and d.loc[~d.ai_evaluation.eq('있음'),'ai_stance'].eq('해당 없음').all()

assert d.label_source.value_counts().to_dict()=={'human':750,'llm':500}
assert d.comment_type.eq('top_level').all()
assert d.groupby('video_id').popularity_rank.apply(lambda s: sorted(s)==list(range(1,51))).all()
assert d.loc[d.label_source.eq('human'),'popularity_rank'].le(30).all()
assert d.loc[d.label_source.eq('llm'),'popularity_rank'].gt(30).all()
def save(df,name):df.to_csv(R/name,index=False,encoding='utf-8-sig')
vr=[]
for (dom,vid),g in d.groupby(['domain','video_id']):
 r=dict(domain=dom,video_id=vid,video_title=g.video_title.iloc[0],n=len(g));
 for k in U:r[k+'_n']=int(g.ai_evaluation.eq(k).sum());r[k+'_pct']=100*r[k+'_n']/len(g)
 for k in V:r[k+'_n']=int(g.ai_stance.eq(k).sum());r[k+'_pct']=100*r[k+'_n']/r['있음_n'] if r['있음_n'] else np.nan
 vr.append(r)
v=pd.DataFrame(vr);dr=[]
for dom in DOM:
 g=v[v.domain.eq(dom)];r=dict(domain=dom,n=int(g.n.sum()),valid_videos=int(g['있음_n'].gt(0).sum()))
 for k in U+V:r[k+'_n']=int(g[k+'_n'].sum());r[k+'_pct']=g[k+'_pct'].mean()
 for k in V:r[k+'_pooled_pct']=100*r[k+'_n']/r['있음_n'] if r['있음_n'] else np.nan
 dr.append(r)
a=pd.DataFrame(dr);save(v,'video_distribution.csv');save(a,'domain_distribution.csv')
