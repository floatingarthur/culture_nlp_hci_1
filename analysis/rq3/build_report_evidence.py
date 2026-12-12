"""Select report examples from full stance inventory, without semantic category assignments."""
import json,pandas as pd
import os
from pathlib import Path
ASSETS=Path(__file__).resolve().parent
P=Path(os.environ['HCI_RUN_DIR']);R=P/'results';q=pd.read_csv(R/'stance_keyword_inventory.csv');z=pd.read_csv(R/'stance_keyword_comment_index.csv');d=pd.read_csv(P/'data/input_1250.csv',keep_default_na=False);s=json.loads((P/'data/report_selection.json').read_text(encoding='utf-8'));rows=[]
for dom,g in s.items():
 for k,words in g.items():
  stance,script=k.split('|')
  for term in words.split(','):
   x=q[(q.domain==dom)&(q.group==stance)&(q.script==script)&(q.term==term)];assert len(x)==1,(dom,k,term);rows.append(x.iloc[0])
a=pd.DataFrame(rows);a.to_csv(R/'report_selected_keywords.csv',index=False,encoding='utf-8-sig');b=a[['domain','group','script','term']].merge(z,on=['domain','group','script','term'],validate='one_to_many').merge(d[['comment_id','comment_raw','comment_ko','video_title']],on='comment_id',validate='many_to_one');b.to_csv(R/'report_keyword_evidence.csv',index=False,encoding='utf-8-sig');assert b.groupby(['domain','group','script','term']).comment_id.nunique().sort_index().equals(a.set_index(['domain','group','script','term']).comments.sort_index());print(a[['domain','group','script','term','comments','videos','df_rank','tfidf_rank']].to_string(index=False))
