import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))  # repo root
from pptx import Presentation
import zipfile
p=Presentation('presentation/slides.pptx'); W,H=p.slide_width,p.slide_height; n=0
for i,s in enumerate(p.slides,1):
    b=[]
    for sh in s.shapes:
        l,t,r,bt=sh.left,sh.top,sh.left+sh.width,sh.top+sh.height
        if l<0 or t<0 or r>W or bt>H: print('OOB',i,sh.name); n+=1
        if 'Red' not in sh.name: b.append((sh.name,l,t,r,bt))
    for x in range(len(b)):
        for y in range(x+1,len(b)):
            A,B=b[x],b[y]
            ix=min(A[3],B[3])-max(A[1],B[1]); iy=min(A[4],B[4])-max(A[2],B[2])
            if ix>20000 and iy>20000: print('OVER',i,A[0],B[0],round(iy/914400,2)); n+=1
    fonts={r.font.name for sh in s.shapes if sh.has_text_frame for pp in sh.text_frame.paragraphs for r in pp.runs}
    if fonts-{'Calibri','Consolas'}: print(i,fonts)
print('issues',n, len([x for x in zipfile.ZipFile('presentation/slides.pptx').namelist() if 'media' in x]))
