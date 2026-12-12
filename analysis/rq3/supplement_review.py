"""Sensitivity and review materials; provisional labels are not modified."""
import os
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ASSETS=Path(__file__).resolve().parent
P=Path(os.environ['HCI_RUN_DIR']); R=P/'results'; F=P/'figures'; Q=P/'review'; Q.mkdir(exist_ok=True)
d=pd.read_csv(P/'data/input_1250.csv',keep_default_na=False); a=pd.read_csv(R/'domain_distribution.csv'); v=pd.read_csv(R/'video_distribution.csv'); k=pd.read_csv(R/'report_selected_keywords.csv')
V=['긍정','중립 및 혼재','부정']; DOM=['음악·아이돌','드라마','광고','캐릭터·오락','정보전달']
assert len(d)==1250 and d.comment_id.is_unique

def save(x,p):x.to_csv(p,index=False,encoding='utf-8-sig')
rows=[]
for _,g in a.iterrows():
 for s in V:
  rows.append(dict(domain=g.domain,stance=s,n_eval=g['있음_n'],valid_videos=g.valid_videos,equal_video_pct=g[s+'_pct'],pooled_pct=g[s+'_pooled_pct'],pooled_minus_equal_pp=g[s+'_pooled_pct']-g[s+'_pct']))
s=pd.DataFrame(rows);save(s,R/'stance_sensitivity.csv')
m=v[v.domain.eq(DOM[0])]; out=[]
groups=[('all',m)]
if os.environ.get('HCI_FOCUS_VIDEO'):
 groups.append(('exclude_focus_video',m[m.video_id.ne(os.environ['HCI_FOCUS_VIDEO'])]))
for name,sub in groups:
 for x in V:out.append(dict(scope=name,stance=x,n_eval=sub['있음_n'].sum(),valid_videos=sub['있음_n'].gt(0).sum(),equal_video_pct=sub[x+'_pct'].mean(),pooled_pct=100*sub[x+'_n'].sum()/sub['있음_n'].sum()))
save(pd.DataFrame(out),R/'music_video_sensitivity.csv')
k['pooled_df_pct']=100*k.comments/k.group_n;k['max_video_pct']=100*k.max_video_share;k['max_video_comments']=(k.max_video_share*k.comments).round().astype(int);save(k,R/'report_keyword_metrics.csv')
rank=k[(k.domain=='광고')&(k.group=='부정')&(k.script=='latin')&(k.ngram==1)].sort_values('df_rank');save(rank,R/'ads_negative_rank_comparison.csv')
# Random sample 4 of the 20 additional comments per video, independent of current labels.
rng=np.random.default_rng(42); sample=pd.concat([g.iloc[rng.choice(len(g),4,replace=False)] for _,g in d[d.label_source.eq('llm')].sort_values(['video_id','popularity_rank']).groupby('video_id')]);assert len(sample)==100
ent=d[d.domain.eq('캐릭터·오락')].copy(); assert len(ent)==250
# Small calibration set, deliberately selected by current U for diverse boundary cases; not a probability sample.
pilot=pd.concat([g.sample(n=min(n,len(g)),random_state=42) for u,n in [('있음',10),('없음',5),('판단 불가',5)] for g in [ent[ent.ai_evaluation.eq(u)]]])
# To preserve blind review, original labels only in separate answer-key files.
for name,g in [('calibration_20',pilot),('entertainment_all_250',ent),('additional_random_100',sample)]:
 g=g.sort_values('comment_id').sample(frac=1,random_state=42).reset_index(drop=True); g.insert(0,'review_id',[f'{name}-{i+1:03d}' for i in range(len(g))]);
 save(g[['review_id','comment_id','ai_evaluation','ai_stance','label_source']],Q/(name+'_key.csv'))
 blind=g[['review_id','comment_id','video_id','video_title','domain','comment_raw','comment_ko']].copy();
 for col in ['reviewer_U','reviewer_V','rationale','reviewer_id']:blind[col]=''
 save(blind,Q/(name+'_blind.csv'))
# plot with exact values from saved summary.
fonts=font_manager.findSystemFonts(); font=next((f for f in fonts if 'NanumGothic' in f and 'Bold' not in f),None)
if font:font_manager.fontManager.addfont(font);plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
else:plt.rcParams['font.family']='DejaVu Sans'
fig,ax=plt.subplots(figsize=(10,5.2)); colors=['#769F8D','#C2C7CD','#B97976']; y=[]; labels=[]
for j,dom in enumerate(DOM):
 g=a[a.domain.eq(dom)].iloc[0]
 for m,typ in enumerate(['동일 가중','댓글 합산']):
  yy=j*2.5+m*.85; y.append(yy); labels.append(f'{dom} · {typ}'); left=0
  for st,c in zip(V,colors):
   val=g[st+('_pct' if m==0 else '_pooled_pct')];ax.barh(yy,val,left=left,color=c,height=.68,edgecolor='white',linewidth=.5)
   if val>=7:ax.text(left+val/2,yy,f'{val:.1f}',ha='center',va='center',fontsize=9,color='#192936')
   left+=val
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('비율 (%)');ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);ax.legend([plt.Rectangle((0,0),1,1,color=c) for c in colors],V,loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3,frameon=False);ax.set_title('AI 활용 태도: 영상별 동일 가중과 댓글 합산 비교',loc='left',fontsize=14);fig.tight_layout();fig.savefig(F/'stance_sensitivity.png',dpi=220,bbox_inches='tight');plt.close(fig)
print(s.to_string(index=False));print(pd.DataFrame(out).to_string(index=False));print('review samples',len(pilot),len(ent),len(sample),'ent/sample overlap',len(set(ent.comment_id)&set(sample.comment_id)))
