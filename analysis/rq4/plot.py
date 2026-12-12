import os
import pandas as pd,numpy as np,matplotlib.pyplot as plt,matplotlib as mpl,pathlib
from matplotlib.patches import Patch
root=pathlib.Path(os.environ['HCI_RUN_DIR']);r=pd.read_csv(root/'results/direction_rows.csv');c=pd.read_csv(root/'results/direction_contrasts.csv');mpl.rcParams['font.family']=['NanumGothic','Noto Sans CJK KR','Malgun Gothic','DejaVu Sans'];mpl.rcParams['axes.unicode_minus']=False
D=['음악·아이돌','드라마','광고','캐릭터·오락','정보전달'];dims=['quality','authenticity','trust','immersion','social_concern']; names=['품질·완성도','진정성·감정적 수용','신뢰·수용 가능성','몰입·콘텐츠 경험','사회적 영향·대체 우려']; colors=['#377e70','#a9a9b0','#bd6466']
fig,axs=plt.subplots(5,5,figsize=(15,9.8),sharex=True);fig.subplots_adjust(left=.12,right=.985,top=.87,bottom=.12,wspace=.32,hspace=.78)
for i,d in enumerate(D):
 for j,dim in enumerate(dims):
  ax=axs[i,j];a=r[(r.domain==d)&(r.dimension==dim)]; order=['low','high'] if dim=='social_concern' else ['high','low']
  for y,rr in enumerate(order):
   x=a[a.direction==rr].iloc[0]; pos=1-y; lab=('낮은 우려' if rr=='low' else '높은 우려') if dim=='social_concern' else ('긍정' if rr=='high' else '부정'); ax.text(-3,pos,lab,va='center',ha='right',fontsize=8,transform=ax.transData)
   if x.n==0: ax.barh(pos,100,height=.36,color='#f0f0f0');ax.text(50,pos,'자료 없음',ha='center',va='center',fontsize=8,color='#666')
   else:
    left=0
    for v,color in zip(x[['pos_equal','mix_equal','neg_equal']].astype(float)*100,colors):
     ax.barh(pos,v,left=left,height=.36,color=color)
     if v>=22:ax.text(left+v/2,pos,f'{v:.0f}',color='white' if color!='#a9a9b0' else '#333',ha='center',va='center',fontsize=8)
     left+=v
    flag='●' if x.robust else '△' if x.level=='민감/인간근거 제한' else '×';ax.text(100,pos-.25,f'{flag} {x.n}개/{x.k}편',ha='right',va='top',fontsize=7.5,color='#333')
  ax.set_xlim(0,100);ax.set_ylim(-.52,1.45);ax.set_yticks([]);ax.set_xticks([]);[sp.set_visible(False) for sp in ax.spines.values()]
  if i==0:ax.set_title(names[j],fontsize=12,fontweight='bold',pad=14)
  if j==0:ax.text(-.41,.5,d,ha='right',va='center',transform=ax.transAxes,fontsize=12,fontweight='bold')
fig.suptitle('RQ4 | 평가 방향별 AI 활용 태도 분포 (예비 분석)',fontsize=19,fontweight='bold',y=.985)
fig.text(.5,.935,'동일 댓글의 유효 평가를 방향별로 선별한 후 영상별 조건부 비율을 동일 가중 평균',ha='center',fontsize=11)
fig.legend(handles=[Patch(color=co,label=l) for co,l in zip(colors,['AI 긍정','AI 중립 및 혼재','AI 부정'])],loc='lower center',bbox_to_anchor=(.5,.055),ncol=3,frameon=False,fontsize=11)
fig.text(.5,.033,'● 과반/무과반 분류 일관 (인간·합산·영상 제외)   △ 민감/인간 근거 제한   × 댓글 수·영상 수·집중도 기준 미충족',ha='center',fontsize=10)
fig.text(.5,.012,'막대 내부 숫자: 비율(%) 반올림, 하단: 실제 댓글 수/영상 수. 3점 집단은 별도 CSV. 사회적 우려는 낮음/높음으로 해석.',ha='center',fontsize=9,color='#555')
fig.savefig(root/'figures/direction_all_25.png',dpi=190,bbox_inches='tight');plt.close(fig)
# stable contrasts in shared or unshared videos
z=c[c.stable_both].copy(); labs=[f'{a} – {b}' for a,b in zip(z.domain,z.dimension_ko)];fig,ax=plt.subplots(figsize=(10,4.8));y=np.arange(len(z));ax.barh(y-.17,z.delta_pos*100,height=.3,color=colors[0],label='AI 긍정 비율 차이');ax.barh(y+.17,z.delta_neg*100,height=.3,color=colors[2],label='AI 부정 비율 차이');
for i,(_,a) in enumerate(z.iterrows()):
 for off,key in [(-.17,'delta_pos'),(.17,'delta_neg')]:
  v=a[key]*100;ax.text(v+(1.6 if v>=0 else -1.6),i+off,f'{v:+.1f}',va='center',ha='left' if v>=0 else 'right',fontsize=10)
ax.set_yticks(y,labels=labs);ax.invert_yaxis();ax.set_xlim(-105,100);ax.axvline(0,color='#555',lw=.8);ax.grid(axis='x',alpha=.2);ax.set_xlabel('비율 차이(%p): 긍정-부정 평가, 사회적 우려는 낮음-높음');ax.set_title('두 평가 방향 비교에서 차이의 부호가 유지된 4개 조합',fontsize=14,fontweight='bold',pad=15);ax.legend(loc='lower right',frameon=False);fig.text(.5,.01,'같은 영상 내 양극단 비교 가능 영상: 드라마 사회적 우려 3편, 광고 사회적 우려 2편, 광고 품질·신뢰 각 1편.',ha='center',fontsize=9);fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(root/'figures/stable_contrasts.png',dpi=190,bbox_inches='tight');plt.close(fig)
