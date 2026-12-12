import os
from matplotlib import font_manager
import pandas as pd
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
ASSETS=Path(__file__).resolve().parent
P=Path(os.environ['HCI_RUN_DIR']);im=Image.new('RGB',(1408,1072),'#ffffff');d=ImageDraw.Draw(im);fonts=['NanumGothic','Noto Sans CJK KR','Malgun Gothic','DejaVu Sans']
reg=font_manager.findfont(font_manager.FontProperties(family=fonts))
bold=font_manager.findfont(font_manager.FontProperties(family=fonts,weight='bold'))
n_evaluations=int(pd.read_csv(P/'results/domain_distribution.csv')['있음_n'].sum())
def f(s,b=False):return ImageFont.truetype(bold if b else reg,s)
def box(x,y,w,h,title,lines=(),bg='#f0f4f8',fs=30):
 d.rounded_rectangle((x,y,x+w,y+h),radius=19,fill=bg,outline='#acbacc',width=2);total=fs+8+sum(29 for _ in lines);yy=y+(h-total)/2;d.text((x+w/2,yy),title,font=f(fs,True),fill='#273449',anchor='mt');yy+=fs+9
 for line in lines:d.text((x+w/2,yy),line,font=f(23),fill='#47576d',anchor='mt');yy+=29
def arr(x,y,y2):d.line((x,y,x,y2-12),fill='#8292a5',width=4);d.polygon([(x-10,y2-14),(x+10,y2-14),(x,y2)],fill='#8292a5')
box(60,20,1288,80,'RQ3. AI 활용 자체를 어떻게 받아들이는가?',bg='#e5ecf3',fs=34);arr(704,100,128)
box(60,128,1288,120,'AI 활용 평가 여부 분석',['전체 1,250개 댓글 | 있음 · 없음 · 판단 불가','분야별 100% 누적 막대그래프']);arr(704,248,276)
box(60,276,1288,64,f'AI 활용 평가 있음 (U=있음): {n_evaluations}개 댓글',bg='#e5ecf3');d.line((704,340,704,360),fill='#8292a5',width=4);d.line((355,360,1038,360),fill='#8292a5',width=4);arr(355,360,389);arr(1038,360,389)
box(60,389,590,344,'AI 활용 태도 분석',['긍정 · 부정 · 중립 및 혼재','유효 영상별 동일 가중 평균','전체 및 분야별 누적 막대그래프']);d.rounded_rectangle((678,389,1348,733),radius=19,fill='white',outline='#acbacc',width=2);d.text((1013,402),'분야 · 태도별 정규화 키워드 분석',font=f(28,True),fill='#273449',anchor='mt');box(700,445,626,77,'원문 전처리 및 1~3-gram 추출',fs=26);arr(1013,522,539);box(700,539,626,77,'DF 중심 · TF-IDF 보조',fs=26);arr(1013,616,633);box(700,633,626,83,'댓글 수 · 영상 수 · 원문 검토',fs=26)
d.line((355,733,355,755,1013,755,1013,733),fill='#8292a5',width=4);arr(704,755,779);box(60,779,1288,120,'분야별 분석 결과 통합',['태도 분포 + 주요 키워드 표 + 대표 댓글','반복 표현과 실제 문맥에 근거한 평가 맥락 해석']);arr(704,899,927);box(60,927,1288,120,'콘텐츠 분야별 AI 활용 수용 양상 종합 해석',['분야별 공통점·차이점 및 해석의 한계'],bg='#e5ecf3');im.save(P/'figures/RQ3_flow_v3.png')
