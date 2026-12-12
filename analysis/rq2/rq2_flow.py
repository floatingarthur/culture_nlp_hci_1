import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager
base=Path(os.environ["HCI_RUN_DIR"])
fonts={f.name for f in font_manager.fontManager.ttflist}
plt.rcParams['font.family']=next(f for f in ['NanumGothic','Noto Sans CJK KR','Malgun Gothic'] if f in fonts)
fig,ax=plt.subplots(figsize=(8.2,8.8));ax.set(xlim=(0,10),ylim=(0,11));ax.axis('off')
def box(x,y,w,h,title,sub='',fill='#F8FAFC',edge='#C8D1DF'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.14',facecolor=fill,edgecolor=edge,lw=1.25))
    ax.text(x+w/2,y+h*(.66 if sub else .5),title,ha='center',va='center',fontsize=13,fontweight='bold',color='#172B42')
    if sub:ax.text(x+w/2,y+h*.30,sub,ha='center',va='center',fontsize=10,color='#526173')
def arrow(x1,y1,x2,y2):ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,lw=1.2,color='#8593A4'))
def fork(y1,y2):
    ax.plot([5,5],[y1,(y1+y2)/2],color='#8593A4',lw=1.2);ax.plot([2.6,7.4],[(y1+y2)/2]*2,color='#8593A4',lw=1.2)
    for x in [2.6,7.4]:arrow(x,(y1+y2)/2,x,y2)
def join(y1,y2):
    for x in [2.6,7.4]:ax.plot([x,x],[y1,(y1+y2)/2],color='#8593A4',lw=1.2)
    ax.plot([2.6,7.4],[(y1+y2)/2]*2,color='#8593A4',lw=1.2);arrow(5,(y1+y2)/2,5,y2)
box(.35,9.5,9.3,1.1,'최종 분석 데이터 1,250개 댓글','다섯 수용 차원의 0~5점 라벨');arrow(5,9.5,5,9.08)
box(.35,8.02,9.3,1.02,'0점 제외','해당 수용 차원을 언급한 댓글만 포함');fork(8.02,7.53)
box(.35,6.31,4.5,1.20,'영상별 평가 평균','평가 수준 및 강도');box(5.15,6.31,4.5,1.20,'영상별 평가 방향 비율','1~2점 / 3점 / 4~5점');join(6.31,5.77)
box(.35,4.57,9.3,1.17,'분야 내 유효 영상 동일 가중 평균','유효 댓글 수 및 영상 수 기록',fill='#EDF2FA',edge='#8EA5C9');fork(4.57,4.04)
box(.35,2.86,4.5,1.15,'평가 평균 히트맵',fill='#EAF0F8');box(5.15,2.86,4.5,1.15,'평가 방향별 누적 막대그래프',fill='#EAF0F8');join(2.86,2.29)
box(.35,.86,9.3,1.4,'RQ1·RQ2 결과 연결 및 해석','어떤 수용 차원을 언급하며, 그 차원에 대해 어떻게 평가하는가?',fill='#F5F7FA');fig.subplots_adjust(0,0,1,1);fig.savefig(base/'figures/RQ2_flow.png',dpi=200,facecolor='white');plt.close(fig)
