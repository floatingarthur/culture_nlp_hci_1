"""RQ3 v8: domain × stance lexical analysis only. Exact v7 normalization, no semantic annotations."""
import os
from pathlib import Path
import re, unicodedata, json, hashlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer,TfidfTransformer,ENGLISH_STOP_WORDS
ASSETS=Path(__file__).resolve().parent
P=Path(os.environ['HCI_RUN_DIR']); R=P/'results'
d=pd.read_csv(P/'data/input_1250.csv',keep_default_na=False)
assert len(d)==1250 and d.comment_id.is_unique and d.groupby('video_id').size().eq(50).all()
e=d[d.ai_evaluation.eq('있음')].copy().reset_index(drop=True)
assert e.comment_id.is_unique

# Exact, auditable normalization across all domains. Preserve negation, no general morphological analyzer.
stopko=set((ASSETS/'stopwords_ko.txt').read_text(encoding='utf-8').split()); stopen=set(ENGLISH_STOP_WORDS)-{'not','no','never','without','cannot','cant','against'}
def script(t): return 'ko' if len(re.findall('[가-힣]',str(t)))>=len(re.findall('[A-Za-z]',str(t)))*.4 and re.search('[가-힣]',str(t)) else 'latin'
aliases=json.loads((ASSETS/'normalization_map.json').read_text(encoding='utf-8'))
extra_stop={'우와','와우','엄청','넘','참','벌써','really'}
alias_hits=[]
def tokens(t, cid):
 t=unicodedata.normalize('NFKC',str(t)).lower();t=re.sub(r'https?://\S+|@\S+|#\S+|\b\d+:\d+\b',' | ',t);t=re.sub(r'\ba\s*\.\s*i\b|인공지능','ai',t);runs=[];cur=[]
 for m in re.finditer(r'[가-힣]+|[a-z]+(?:[\'’][a-z]+)?|[^\w\s]+',t):
  w=m.group();valid=bool(re.fullmatch(r'[가-힣]+|[a-z]+(?:[\'’][a-z]+)?',w)) and (len(w)>=2 or w in {'안','못','없'}) and w not in stopko|stopen and not re.fullmatch('[ㅋㅎㅠㅜ]+',w)
  if valid and w not in extra_stop:
   norm=aliases.get(w,w)
   if norm!=w:alias_hits.append((cid,w,norm))
   cur.append(norm)
  elif cur:runs.append(cur);cur=[]
 if cur:runs.append(cur)
 return [' '.join(run[i:i+k]) for run in runs for k in (1,2,3) for i in range(len(run)-k+1)]
e['script']=e.comment_raw.map(script)
rows=[]; hits=[]; groups=[]; novel=[]
for lang,s in e.groupby('script'):
 s=s.reset_index(drop=True); docs=[tokens(t,cid) for t,cid in zip(s.comment_raw,s.comment_id)]; cv=CountVectorizer(analyzer=lambda x:x); X=cv.fit_transform(docs); B=X.copy(); B.data[:]=1; T=TfidfTransformer().fit_transform(X);terms=cv.get_feature_names_out();ids=s.comment_id.to_numpy();vid=s.video_id.to_numpy();sources=s.label_source.to_numpy()
 for dom in e.domain.unique():
  domain=s.domain.eq(dom).to_numpy()
  for kind,label,mask in [('stance',st,s.ai_stance.eq(st).to_numpy()) for st in ['긍정','부정','중립 및 혼재']]:
   idx=np.flatnonzero(domain&mask);n=len(idx)
   if not n:continue
   v=np.unique(vid[idx]);h=int(sum(sources[idx]=='human'));l=n-h
   groups.append(dict(domain=dom,group_kind=kind,group=label,group_name=label,script=lang,n=n,videos=len(v),human_n=h,llm_n=l))
   df=np.asarray(B[idx].sum(axis=0)).ravel();tf=np.mean([np.asarray(T[idx[vid[idx]==x]].mean(axis=0)).ravel() for x in v],axis=0);dfv=100*np.mean([np.asarray(B[idx[vid[idx]==x]].mean(axis=0)).ravel() for x in v],axis=0)
   ref=np.flatnonzero(domain&~mask); refdf=np.asarray(B[ref].sum(axis=0)).ravel() if len(ref) else np.zeros(len(terms));
   for j in np.flatnonzero(df>=2):
    hh=idx[B[idx,j].toarray().ravel()>0];per=pd.Series(vid[hh]).value_counts();hc=int(sum(sources[hh]=='human'));lc=len(hh)-hc
    tier='core' if len(per)>=2 and len(hh)>=3 else 'limited' if len(per)>=2 else 'single_video'
    rec=dict(domain=dom,group_kind=kind,group=label,group_name=label,script=lang,ngram=terms[j].count(' ')+1,term=terms[j],tier=tier,comments=len(hh),videos=len(per),human=hc,llm=lc,max_video_share=per.max()/len(hh),group_n=n,group_videos=len(v),human_group_n=h,llm_group_n=l,df_equal_video_pct=dfv[j],tfidf_equal_video=tf[j],ref_n=len(ref),ref_comments=int(refdf[j]),df_difference_pp=100*(len(hh)/n-refdf[j]/len(ref)) if len(ref) else np.nan)
    rows.append(rec)
    for i in hh:hits.append(dict(domain=dom,group_kind=kind,group=label,script=lang,term=terms[j],comment_id=ids[i],video_id=vid[i],label_source=sources[i],popularity_rank=int(s.popularity_rank.iloc[i])))
   # Additional-only expression inventory, including singletons; not a claim of domain-common evidence.
   if kind=='stance' and l:
    for j in np.flatnonzero(df>=1):
     hh=idx[B[idx,j].toarray().ravel()>0]
     if any(sources[hh]=='human'):continue
     per=pd.Series(vid[hh]).value_counts();novel.append(dict(domain=dom,stance=label,script=lang,term=terms[j],ngram=terms[j].count(' ')+1,llm_comments=len(hh),videos=len(per),comment_ids='|'.join(ids[hh]),max_video_share=per.max()/len(hh),tfidf_equal_video=tf[j]))
q=pd.DataFrame(rows);g=pd.DataFrame(groups);z=pd.DataFrame(hits);nov=pd.DataFrame(novel)
# Keep full inventory. Rank within tier, group, script and ngram; tie-break by support.
keys=['domain','group_kind','group','script','ngram','tier'];q=q.sort_values(keys+['tfidf_equal_video','videos','comments','term'],ascending=[True]*len(keys)+[False,False,False,True]);q['tfidf_rank']=q.groupby(keys).cumcount()+1
q=q.sort_values(keys+['df_equal_video_pct','videos','comments','term'],ascending=[True]*len(keys)+[False,False,False,True]);q['df_rank']=q.groupby(keys).cumcount()+1
for df,name in [(q,'stance_keyword_inventory.csv'),(g,'stance_keyword_group_support.csv'),(z,'stance_keyword_comment_index.csv'),(q[(q.tier.eq('core'))&((q.tfidf_rank<=20)|(q.df_rank<=20))],'stance_keyword_core.csv'),(q[q.tier.eq('limited')],'stance_keyword_limited.csv'),(nov.sort_values(['domain','stance','llm_comments','videos','tfidf_equal_video'],ascending=[True,True,False,False,False]),'additional_only_terms.csv')]:df.to_csv(R/name,index=False,encoding='utf-8-sig')
summary=q.groupby(['group_kind','tier']).size().unstack(fill_value=0);print(summary.to_string());print('additional only repeated',len(nov[nov.llm_comments>=2]),'cross-video',len(nov[(nov.llm_comments>=2)&(nov.videos>=2)]));print('input',len(d),'evaluation',len(e),'human/llm',e.label_source.value_counts().to_dict())
meta={'input_sha256':hashlib.sha256((P/'data/input_1250.csv').read_bytes()).hexdigest(),'comments':len(d),'evaluation_comments':len(e),'inventory':len(q),'additional_only_repeated':int((nov.llm_comments>=2).sum()),'additional_only_cross_video':int(((nov.llm_comments>=2)&(nov.videos>=2)).sum()),'notes':'Exact dictionary-normalized original-language forms; same-script IDF on all U=yes comments; equal video weighting within groups; no semantic category assignment; contrast is descriptive DF difference only; no causal or significance claims.'};(P/'logs/keyword_verification.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')

# Audit original variants to unique comment IDs and video IDs.
au=pd.DataFrame(alias_hits,columns=['comment_id','original','normalized']).drop_duplicates().merge(e[['comment_id','domain','video_id','label_source','ai_stance']],on='comment_id',validate='many_to_one')
au.to_csv(R/'normalization_audit.csv',index=False,encoding='utf-8-sig')
assert not z.duplicated(['domain','group_kind','group','script','term','comment_id']).any()
assert (q.comments==q.human+q.llm).all()
assert len(d)==1250
print('normalized variants',au.original.nunique(),'changed comments',au.comment_id.nunique())
