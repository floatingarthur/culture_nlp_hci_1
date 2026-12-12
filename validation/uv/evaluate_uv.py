"""Score completed independent OOF predictions. Never generate labels."""
import argparse,json, pathlib, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score,classification_report,confusion_matrix
P=pathlib.Path
U=['있음','없음','판단 불가']; V=['긍정','부정','중립 및 혼재','해당 없음']; J=['있음|'+v for v in V[:3]]+['없음|해당 없음','판단 불가|해당 없음']
DIMS=['quality','authenticity','trust','immersion','social_concern']; METHODS=['zero_shot','random_few_shot','balanced_few_shot']
def validate(rows,expected):
    if not isinstance(rows,list): raise ValueError('predictions must be a list')
    p=pd.DataFrame(rows)
    if set(p.columns)!={'row_id','ai_evaluation','ai_stance'}: raise ValueError('bad columns')
    if not p.row_id.is_unique or set(p.row_id)!=set(expected) or len(p)!=len(expected): raise ValueError('missing, duplicate, or foreign row_id')
    if not p.ai_evaluation.isin(U).all() or not p.ai_stance.isin(V).all(): raise ValueError('invalid class')
    if not ((p.ai_evaluation=='있음')==(p.ai_stance!='해당 없음')).all(): raise ValueError('invalid U/V pair')
    return p

def metrics(y,p,labels):
    if not len(y): return dict(n=0,accuracy=None,macro_f1=None,kappa=None)
    k=cohen_kappa_score(y,p,labels=labels)
    return dict(n=len(y),accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=labels,average='macro',zero_division=0),kappa=float(k) if np.isfinite(k) else None)

def weighted_distribution(df, group, field, labels, mask=None):
    if mask is not None: df=df.loc[mask]
    rec=[]
    for k,t in df.groupby(group,sort=True):
        if not isinstance(k,tuple): k=(k,)
        by=t.groupby(['video_id',field]).size().unstack(fill_value=0).reindex(columns=labels,fill_value=0); pct=by.div(by.sum(axis=1),axis=0).mean()*100
        rec.extend([{**dict(zip(group,k)),'label':c,'pct':pct[c],'n':len(t),'k':len(by),'max_video_share':t.video_id.value_counts(normalize=True).max()} for c in labels])
    return pd.DataFrame(rec,columns=group+['label','pct','n','k','max_video_share'])

def rq3(df):
    a=weighted_distribution(df,['domain'],'ai_evaluation',U);a['indicator']='U'
    b=weighted_distribution(df,['domain'],'ai_stance',V[:3],df.ai_evaluation=='있음');b['indicator']='V_given_U_yes'
    return pd.concat([a,b],ignore_index=True)

def rq4(df):
    tmp=df.loc[df.ai_evaluation=='있음'].melt(id_vars=['domain','video_id','ai_stance'],value_vars=DIMS,var_name='dimension',value_name='score');tmp=tmp[tmp.score>0].copy();tmp['direction']=np.select([tmp.score<=2,tmp.score==3],['1-2','3'],default='4-5')
    return weighted_distribution(tmp,['domain','dimension','direction'],'ai_stance',V[:3])

def compare(g,p,keys):
    m=g.merge(p,on=keys+['label'],how='outer',suffixes=('_human','_pred'),validate='one_to_one');m['delta_pp']=m.pct_pred-m.pct_human;m['abs_delta_pp']=m.delta_pp.abs();m['both_available']=m.pct_human.notna()&m.pct_pred.notna();return m

def majority(df):
    labels=df.groupby(['domain','dimension','direction'],sort=True)[['label','pct']].apply(lambda x: next((c for c in ['긍정','부정'] if ((x.label==c)&(x.pct>50)).any()),'복합')).rename('majority').reset_index();return labels

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--predictions',required=True,type=P,help='folder containing method/fold_N/batch_XX/predictions.json'); ap.add_argument('--out',default='results',type=P); ap.add_argument('--data',required=True,type=P,help='evaluation inputs'); args=ap.parse_args(); base=args.data; g=pd.read_csv(base/'gold_labels.csv',keep_default_na=False); assert len(g)==750 and g.row_id.is_unique; manifest=json.loads((base/'manifest.json').read_text(encoding='utf-8')); out=args.out; out.mkdir(parents=True,exist_ok=True)
    methods=[]; all_scores=[]; all_errors=[]; all_preds=[]; all_reports=[]; all_conf=[]; r3s=[]; r4s=[]; maj=[]; downstream=[]
    for method in METHODS:
        entries=[x for x in manifest if x['method']==method]; pieces=[]; missing=[]
        for e in entries:
            path=args.predictions/e['relative_path']/'predictions.json'
            if not path.is_file(): missing.append(e['relative_path']);continue
            try:
                obj=json.loads(path.read_text(encoding='utf-8-sig'));p=validate(obj['predictions'],e['row_ids']);p['fold']=e['fold'];pieces.append(p)
            except Exception as err: raise ValueError(f'{path}: {err}') from err
        if missing:
            methods.append({'method':method,'status':'INCOMPLETE','missing_batches':missing,'valid_rows':sum(len(x) for x in pieces)});continue
        pred=pd.concat(pieces,ignore_index=True);assert len(pred)==750 and pred.row_id.is_unique
        pred=pred.merge(g[['row_id','fold']],on='row_id',suffixes=('','_gold'),validate='one_to_one');assert (pred.fold==pred.fold_gold).all();pred=pred.drop(columns='fold_gold')
        a=g.merge(pred,on=['row_id','fold'],suffixes=('_h','_p'),validate='one_to_one'); assert len(a)==750
        methods.append({'method':method,'status':'COMPLETE','valid_rows':750});all_preds.append(pred.assign(method=method));
        for scope,b in [('all',a)]+[(f'fold_{i}',x) for i,x in a.groupby('fold')]+[(f'domain:{i}',x) for i,x in a.groupby('domain')]:
            both=b[(b.ai_evaluation_h=='있음')&(b.ai_evaluation_p=='있음')]
            cases=[('U',b.ai_evaluation_h,b.ai_evaluation_p,U),('V_all',b.ai_stance_h,b.ai_stance_p,V),('V_both_yes',both.ai_stance_h,both.ai_stance_p,V[:3]),('joint',b.ai_evaluation_h+'|'+b.ai_stance_h,b.ai_evaluation_p+'|'+b.ai_stance_p,J)]
            for name,y,yhat,labels in cases:
                all_scores.append({'method':method,'scope':scope,'indicator':name,**metrics(y,yhat,labels)})
                if scope=='all':
                    report=classification_report(y,yhat,labels=labels,output_dict=True,zero_division=0) if len(y) else {}
                    all_reports.extend({'method':method,'indicator':name,'class':c,**report[c]} for c in labels if c in report)
                    c=confusion_matrix(y,yhat,labels=labels)
                    all_conf.extend({'method':method,'indicator':name,'human':x,'pred':z,'count':int(c[i,j])} for i,x in enumerate(labels) for j,z in enumerate(labels))
        all_errors.append(a.loc[(a.ai_evaluation_h!=a.ai_evaluation_p)|(a.ai_stance_h!=a.ai_stance_p)].assign(method=method));h=g.copy();p=g.drop(columns=['ai_evaluation','ai_stance']).merge(pred.drop(columns='fold'),on='row_id',validate='one_to_one')
        c3=compare(rq3(h),rq3(p),['domain','indicator']).assign(method=method);r3s.append(c3)
        c4=compare(rq4(h),rq4(p),['domain','dimension','direction']).assign(method=method);r4s.append(c4)
        m=majority(rq4(h)).merge(majority(rq4(p)),on=['domain','dimension','direction'],how='outer',suffixes=('_human','_pred'));m['same_majority']=m.majority_human.notna()&m.majority_pred.notna()&(m.majority_human==m.majority_pred);maj.append(m.assign(method=method))
        for kind,comp,keys in [('RQ3',c3,['domain','indicator']),('RQ4',c4,['domain','dimension','direction'])]:
            for block,t in [('all',comp),*([(k,x) for k,x in comp.groupby('indicator')] if kind=='RQ3' else [])]:
                available=t[t.both_available]; downstream.append({'method':method,'analysis':kind,'block':block,'groups_union':len(t[keys].drop_duplicates()),'groups_both_available':len(available[keys].drop_duplicates()),'MAE_pp_matched_groups':available.abs_delta_pp.mean() if len(available) else None})
    # Descriptive comparison of existing data only, not model performance.
    current=pd.read_csv(base/'current_labels_1250.csv',keep_default_na=False); assert len(current)==1250
    compare(rq3(g),rq3(current),['domain','indicator']).to_csv(out/'existing_RQ3_750_vs_1250_descriptive.csv',index=False,encoding='utf-8-sig');compare(rq4(g),rq4(current),['domain','dimension','direction']).to_csv(out/'existing_RQ4_750_vs_1250_descriptive.csv',index=False,encoding='utf-8-sig')
    for name,rows in [('scores',all_scores),('per_class',all_reports),('confusion',all_conf),('downstream_summary',downstream)]:
        if rows: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    for name,rows in [('oof_predictions',all_preds),('discordant_labels',all_errors),('RQ3_reproduction',r3s),('RQ4_reproduction',r4s),('RQ4_majority',maj)]:
        if rows: pd.concat(rows,ignore_index=True).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    (out/'run_status.json').write_text(json.dumps(methods,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(methods,ensure_ascii=False,indent=2)); print('No new OOF metric for incomplete methods; existing comparison is descriptive only.')
if __name__=='__main__':main()
