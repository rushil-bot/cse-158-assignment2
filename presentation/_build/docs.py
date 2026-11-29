import sys,json
import os
HERE=os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.join(HERE,'..','..'))  # repo root
sys.path.insert(0,HERE)
from clips import CLIPS
from cues import CUES
J=json.load(open(HERE+'/log.json',encoding='utf8')); LOG,T,tot=J['log'],J['times'],J['total']
mm=lambda x:f'{round(x)//60:02d}:{round(x)%60:02d}'
W=[len(x.split()) for _,x in CLIPS]; N=sum(W)
f=lambda n:f'{n:,}'
DUR='presentation/audio/durations.json'
REAL=os.path.exists(DUR)
if REAL:  # use the measured Sable clip lengths + 1 s gap
    D=[c['seconds'] for c in json.load(open(DUR))['clips']]; T=[]; t=0
    for d in D: T.append((t,t+d)); t+=d+1
    tot=t-1
o=['# Narration for Sable','',
'Voice **Sable - Soft & Natural Narration**, model **eleven_v4**. Stability **0.35–0.45**, similarity boost **0.65**. Post-processing: laptop-mic EQ (110 Hz–7.5 kHz band-pass, faint pink room tone) and loudness normalised to about −16 LUFS.','',
(f'{f(N)} spoken words. The generated Sable clips total **{mm(sum(D))}** of speech ({N/sum(D)*60:.0f} words per minute). With 1 second of silence between clips the runtime is **{mm(tot)}**.' if REAL else f'{f(N)} spoken words at **180 words per minute** (measured on Sable) is **{mm(N/3)}** of speech. With about 1 second of silence per clip the planned runtime is **{mm(tot)}**.'),'',
'Generate one recording per plain-text block at normal speed. Do not slow the voice down. Timecodes are targets, so align the cuts to the recordings.','']
for i,(t,x) in enumerate(CLIPS,1):
    a,b=T[i-1]
    o+=[f'## Clip {i:02d} · {t}','',f'Slide {i} · {mm(a)}–{mm(b)} · {W[i-1]} words','','```text',x,'```','']
open('presentation/narration_script.md','w',encoding='utf8').write('\n'.join(o).rstrip()+'\n')

ANN={7:'red circle + arrow on the no-cabin bar',19:'red circle + arrow on the airline-rate point at unseen (0)',22:'red circle + arrow on ground service',23:'real review in a plain box',24:'two real reviews in plain boxes'}
BOX=[2,16,26]
o=['# Recording shot list','',
(f'One clip per slide. Timeline is **{mm(tot)}**, built from the measured lengths of the generated clips in `presentation/audio/laptop_mic/` plus a 1 second gap between clips.' if REAL else f'One clip per slide. Timeline is **{mm(tot)}**: {f(N)} words at 180 words per minute plus a 1 second gap after each clip. Timecodes are edit targets. Align cuts to the recorded voice.'),'',
'Open [the slides](slides.pptx) and [the executed workbook](../submission/workbook.html). Cell indices are zero-based. Markdown cells have no input prompt. When a clip lists several screens, start on the slide and follow the cues in order.','',
'Annotations already drawn on slides: '+'; '.join(f'slide {k}, {v}' for k,v in ANN.items())+'. Boxed takeaways are only on slides '+', '.join(map(str,BOX))+'.','',
'| Clip | Time | Words | Slide | Evidence | On-slide annotation |','|---|---|---|---|---|---|']
for i in range(1,27):
    a,b=T[i-1]; o.append(f"| {i:02d} | {mm(a)}–{mm(b)} | {W[i-1]} | {i} | {', '.join(CUES[i]['evidence'])} | {ANN.get(i,'')} |")
for i,(t,x) in enumerate(CLIPS,1):
    a,b=T[i-1]
    o+=['',f'## Clip {i:02d} · {mm(a)}–{mm(b)}','',f'**Slide {i}: {t}**','',CUES[i]['what']]
    if i in ANN: o+=['',f'Annotation: {ANN[i]}.']
    if CUES[i]['cues']: o+=['']+['- '+c for c in CUES[i]['cues']]
open('presentation/shot_list.md','w',encoding='utf8').write('\n'.join(o)+'\n')

SEC=lambda i:'Opening' if i==1 else '1. Predictive task' if i<4 else '2. Data and exploration' if i<9 else '3. Modeling' if i<13 else '4. Evaluation' if i<25 else '5. Related work'
o=['# Slide outline','','26 slides in 16:9, one narration clip each. Pale sky-blue background, navy title band, Calibri (Consolas for code only), white table and code panels, red for annotations, yellow highlighter rows. A small plane on a dashed line at the bottom right moves along as the deck goes on. The workbook uses zero-based cell indices.','',
'| Slide / clip | Rubric section | Title |','|---|---|---|']
o+=[f'| {i:02d} | {SEC(i)} | {t} |' for i,(t,_) in enumerate(CLIPS,1)]
for i,(t,_) in enumerate(CLIPS,1):
    o+=['',f'## Slide {i}: {t}','',f"**Workbook**  {', '.join(CUES[i]['evidence'])}",'',f"**Clip {i:02d}**  {CUES[i]['what']}",'']+LOG[str(i)]
    while o[-1]=='': o.pop()
o+=['','Related-work citations are in Cell 95 of the workbook and in the speaker notes for slides 25 and 26.']
open('presentation/slides_outline.md','w',encoding='utf8').write('\n'.join(o)+'\n')

# checks
from pptx import Presentation
import re
p=Presentation('presentation/slides.pptx'); md=open('presentation/narration_script.md',encoding='utf8').read()
bl=re.findall(r'```text\n(.*?)\n```',md,re.S)
print(len(bl),sum(len(b.split()) for b in bl))
norm=lambda s:' '.join(s.split())
for i,s in enumerate(p.slides):
    assert norm(bl[i]) in norm(s.notes_slide.notes_text_frame.text),i
    assert s.shapes.title.text_frame.text==CLIPS[i][0],i
print('notes+titles ok',len(p.slides))
