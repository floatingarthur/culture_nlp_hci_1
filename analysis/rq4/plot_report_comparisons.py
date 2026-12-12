import os
import pandas as pd,numpy as np,matplotlib.pyplot as plt,matplotlib as mpl
from matplotlib.patches import Patch
from pathlib import Path
root=Path(os.environ['HCI_RUN_DIR']); r=pd.read_csv(root/'results/direction_rows.csv')
mpl.rcParams['font.family']=['NanumGothic','Noto Sans CJK KR','Malgun Gothic','DejaVu Sans'];mpl.rcParams['axes.unicode_minus']=False
D=['음악·아이돌','드라마','광고','캐릭터·오락','정보전달']; colors=['#377e70','#a9a9b0','#bd6466']; labels=['AI 긍정','AI 중립 및 혼재','AI 부정']; flags={'일관':'●','민감/인간근거 제한':'△','근거 제한':'×','없음':'–'}
def bar(ax,rows,title):
 for i,(_,x) in enumerate(rows.iterrows()):
  left=0
  for val,col in zip(x[['pos_equal','mix_equal','neg_equal']].astype(float)*100,colors):
   ax.barh(i,val,left=left,height=.66,color=col)
   if val>=9:ax.text(left+val/2,i,f'{val:.1f}',ha='center',va='center',fontsize=10,color='white' if col!=colors[1] else '#222')
   left+=val
  ax.text(102,i,f"{flags[x.level]} {x.n}개/{x.k}편",va='center',fontsize=10,clip_on=False)
 ax.set_xlim(0,100);ax.set_ylim(len(rows)-.5,-.5);ax.set_yticks(np.arange(len(rows)),labels=rows['label']);ax.set_xticks([0,25,50,75,100],labels=['0','25','50','75','100%']);ax.set_title(title,loc='left',fontweight='bold',fontsize=13,pad=9);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.tick_params(axis='both',length=0,labelsize=10);[s.set_visible(False) for s in ax.spines.values()]
def legend(fig):fig.legend([Patch(color=c) for c in colors],labels,loc='lower center',bbox_to_anchor=(.5,.05),ncol=3,frameon=False,fontsize=10)
fig,axs=plt.subplots(2,1,figsize=(9,6.6));fig.subplots_adjust(left=.22,right=.80,top=.85,bottom=.19,hspace=.48)
for ax,dim,title in zip(axs,['quality','immersion'],['품질·완성도 긍정 평가(4~5점)','몰입·콘텐츠 경험 긍정 평가(4~5점)']):
 z=r[(r.dimension==dim)&(r.direction=='high')].set_index('domain').loc[D].reset_index();z['label']=z.domain;bar(ax,z,title)
fig.suptitle('동일 수용 차원의 긍정 평가 집단: 분야별 AI 활용 태도',fontsize=15,fontweight='bold',y=.97);fig.text(.5,.91,'영상별 조건부 비율의 동일 가중 평균',ha='center',fontsize=11);legend(fig);fig.text(.5,.019,'● 일관   △ 민감/인간 근거 제한   × 표본·집중도 기준 미충족',ha='center',fontsize=9);fig.savefig(root/'figures/positive_quality_immersion.png',dpi=200,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4.2));fig.subplots_adjust(left=.25,right=.80,top=.76,bottom=.27);z=r[(r.dimension=='social_concern')&r.domain.isin(['광고','드라마'])&r.direction.isin(['low','high'])].copy();z['domain']=pd.Categorical(z.domain,['광고','드라마'],ordered=True);z['direction']=pd.Categorical(z.direction,['low','high'],ordered=True);z=z.sort_values(['domain','direction']);z['label']=z.domain.astype(str)+' / '+z.direction.map({'low':'낮은 우려','high':'높은 우려'}).astype(str);bar(ax,z,'낮은 우려(1~2점)와 높은 우려(4~5점)');fig.suptitle('사회적 영향·대체 우려와 AI 활용 태도',fontsize=15,fontweight='bold',y=.96);fig.text(.5,.87,'광고와 드라마의 비교 · 영상 동일 가중 조건부 비율',ha='center',fontsize=11);legend(fig);fig.text(.5,.015,'● 일관   △ 민감/인간 근거 제한   |   우려 점수는 긍정·부정 점수가 아님',ha='center',fontsize=9);fig.savefig(root/'figures/social_concern_comparison.png',dpi=200,bbox_inches='tight');plt.close(fig)
