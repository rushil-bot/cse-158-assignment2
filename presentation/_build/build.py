import sys, re, copy, json
import os
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, '..', '..'))  # repo root
sys.path.insert(0, HERE)
from clips import CLIPS
from cues import CUES
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from lxml import etree

FONT = 'Calibri'
INK = RGBColor(0x22, 0x22, 0x22)
GREY = RGBColor(0x4A, 0x5B, 0x6C)
RED = RGBColor(0xC6, 0x28, 0x28)
MARK = RGBColor(0xFF, 0xF0, 0xA6)
NAVY = RGBColor(0x1B, 0x3A, 0x5C)
SKY = RGBColor(0xE6, 0xF0, 0xF8)
WHITE = RGBColor(255, 255, 255)

SRC = 'presentation/_backup/slides_pre_humanize.pptx'
prs = Presentation(SRC)
SOURCES = {}
for i in (25, 26):
    n = prs.slides[i - 1].notes_slide.notes_text_frame.text
    SOURCES[i] = n[n.index('Sources'):]
title_only = [l for l in prs.slide_layouts if l.name == 'Title Only'][0]
LOG = {}          # slide -> markdown lines for the outline
cur = None


def start(n):
    global cur
    cur = n
    s = prs.slides[n - 1]
    for rel in s.part.rels.values():
        if rel.reltype == RT.SLIDE_LAYOUT:
            rel._target = title_only.part
    for sh in list(s.shapes):
        sh._element.getparent().remove(sh._element)
    for rid, rel in list(s.part.rels.items()):
        if rel.reltype == RT.IMAGE:
            s.part.rels.pop(rid)
    bg = s.background.fill
    bg.solid(); bg.fore_color.rgb = NAVY if n == 1 else SKY
    LOG[n] = []
    return s


def style(run, size, bold=False, color=INK, font=FONT):
    run.font.name = font; run.font.size = Pt(size); run.font.bold = bold
    run.font.italic = False; run.font.color.rgb = color


def rich(p, text, size, color=INK, bold=False):
    """**bold** and `code` inline."""
    for tok in re.split(r'(\*\*.+?\*\*|`.+?`)', text):
        if not tok:
            continue
        r = p.add_run()
        if tok.startswith('**'):
            r.text = tok[2:-2]; style(r, size, True, color)
        elif tok.startswith('`'):
            r.text = tok[1:-1]; style(r, size - 1, bold, color, 'Consolas')
        else:
            r.text = tok; style(r, size, bold, color)


def frame(sh, wrap=True, anchor=MSO_ANCHOR.TOP, margin=0.0):
    tf = sh.text_frame
    tf.word_wrap = wrap; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    return tf


def noline(sh):
    sh.line.fill.background(); sh.shadow.inherit = False


def plane(s, cx, cy, size, rot=0, color=NAVY):
    # simple top-view plane pointing right, drawn by hand on a 100 x 100 grid
    pts = [(100, 50), (90, 45), (62, 44), (36, 4), (25, 4), (38, 44), (16, 45), (7, 32), (0, 32), (5, 50),
           (0, 68), (7, 68), (16, 55), (38, 56), (25, 96), (36, 96), (62, 56), (90, 55)]
    fb = s.shapes.build_freeform(pts[0][0], pts[0][1], scale=Inches(size) / 100.0)
    fb.add_line_segments(pts[1:], close=True)
    sh = fb.convert_to_shape(Inches(cx - size / 2), Inches(cy - size / 2))
    sh.fill.solid(); sh.fill.fore_color.rgb = color; noline(sh); sh.rotation = rot; sh.name = 'Red plane'


def dashed(s, pts, color, width):
    k = 914400
    fb = s.shapes.build_freeform(int(pts[0][0] * k), int(pts[0][1] * k), scale=1.0)
    fb.add_line_segments([(int(a * k), int(b * k)) for a, b in pts[1:]], close=False)
    sh = fb.convert_to_shape()
    sh.fill.background(); sh.line.color.rgb = color; sh.line.width = Pt(width); sh.shadow.inherit = False
    ln = sh.line._get_or_add_ln(); d = etree.SubElement(ln, qn('a:prstDash')); d.set('val', 'dash'); sh.name = 'Red path'


def chrome(s):
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.92))
    band.name = 'Red band'; band.fill.solid(); band.fill.fore_color.rgb = NAVY; noline(band)
    a, b = 8.9, 12.2
    px = a + (b - a) * (cur - 2) / 24.0
    dashed(s, [(a, 7.2), (b, 7.2)], RGBColor(0x8F, 0xAC, 0xC6), 1.25)
    plane(s, px, 7.2, 0.3)


def title(s, text, size=30, x=0.6, y=0.1, w=12.1, h=0.72):
    if cur > 1: y, h = 0.1, 0.72; chrome(s)
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = 'Title'
    nvpr = tb._element.find(qn('p:nvSpPr')).find(qn('p:nvPr'))
    etree.SubElement(nvpr, qn('p:ph')).set('type', 'title')
    cnv = tb._element.find(qn('p:nvSpPr')).find(qn('p:cNvSpPr'))
    cnv.attrib.pop('txBox', None)
    tf = frame(tb, anchor=MSO_ANCHOR.MIDDLE)
    tf.paragraphs[0].alignment = PP_ALIGN.LEFT
    rich(tf.paragraphs[0], text, size, bold=True, color=WHITE)
    # small slide number
    if cur > 1:
        pn = s.shapes.add_textbox(Inches(12.3), Inches(7.06), Inches(0.6), Inches(0.28)); pn.name = 'Page'
        ptf = frame(pn); ptf.paragraphs[0].alignment = PP_ALIGN.RIGHT
        rich(ptf.paragraphs[0], str(cur), 12, GREY)


def text(s, x, y, w, h, t, size=20, color=INK, bold=False, align=None, log=True, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = frame(tb, anchor=anchor)
    for k, line in enumerate(t.split('\n')):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        if align: p.alignment = align
        rich(p, line, size, color, bold)
    if log: LOG[cur] += [t.replace('\n', '  \n'), '']
    return tb


def bullets(s, x, y, w, h, items, size=20, gap=10):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = frame(tb)
    for k, it in enumerate(items):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        pPr = p._p.get_or_add_pPr()
        pPr.set('marL', '228600'); pPr.set('indent', '-228600')
        bf = etree.SubElement(pPr, qn('a:buFont')); bf.set('typeface', 'Arial')
        bc = etree.SubElement(pPr, qn('a:buChar')); bc.set('char', '•')
        rich(p, it, size)
    LOG[cur] += ['- ' + it for it in items] + ['']
    return tb


def box(s, x, y, w, h, t, size=19, log=True):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = 'Plain box'
    sh.fill.solid(); sh.fill.fore_color.rgb = WHITE; sh.line.color.rgb = NAVY; sh.line.width = Pt(1.5); sh.shadow.inherit = False
    tf = frame(sh, anchor=MSO_ANCHOR.MIDDLE, margin=0.15)
    for k, line in enumerate(t.split('\n')):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        if k: p.space_before = Pt(5)
        rich(p, line, size)
    if log: LOG[cur] += ['> ' + t.replace('\n', '  \n> '), '']
    return sh


def code(s, x, y, w, lines, size=15):
    h = len(lines) * size * 1.22 / 72 + 0.25
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tb.name = 'Code'
    tb.fill.solid(); tb.fill.fore_color.rgb = WHITE
    tf = frame(tb, wrap=False, margin=0.12)
    for k, l in enumerate(lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = l; style(r, size, font='Consolas')
    LOG[cur] += ['```python'] + lines + ['```', '']
    return tb


def table(s, x, y, widths, rows, size=18, rh=0.46, left=1, hi=None, boldcol=None):
    g = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(widths)), Inches(rh * len(rows)))
    t = g.table
    tp = t._tbl.tblPr
    for a in ('bandRow', 'firstRow'): tp.set(a, '0')
    tp.find(qn('a:tableStyleId')).text = '{5940675A-B579-460E-94D1-54222C63F5DA}'
    for j, w in enumerate(widths): t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rh)
        for j, v in enumerate(row):
            c = t.cell(i, j); c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_top = c.margin_bottom = Inches(0.03); c.margin_left = c.margin_right = Inches(0.1)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j < left else PP_ALIGN.CENTER
            rich(p, v, size, bold=(i == 0 or i == hi), color=WHITE if i == 0 else INK)
            if i == 0:
                c.fill.solid(); c.fill.fore_color.rgb = NAVY
            elif i == hi:
                c.fill.solid(); c.fill.fore_color.rgb = MARK
            else:
                c.fill.solid(); c.fill.fore_color.rgb = WHITE
    LOG[cur] += ['| ' + ' | '.join(rows[0]) + ' |', '|' + ' --- |' * len(rows[0])]
    LOG[cur] += ['| ' + ' | '.join(r) + ' |' for r in rows[1:]] + ['']
    return g


def fig(s, name, x, y, w=None, h=None, cell=''):
    path = f'figures/{name}'
    W, H = Image.open(path).size
    if w is None: w = h * W / H
    h = w * H / W
    pic = s.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h)); pic.name = name
    pic._element.nvPicPr.cNvPr.set('descr', name)
    LOG[cur] += [f'**Figure** [figures/{name}](../figures/{name}), {cell}', '']
    k = w / 2000.0     # figure pixel coords measured on a 2000px-wide copy
    if W < 2000: k = w / W
    return lambda px, py: (x + px * k, y + py * k)


def ellipse(s, m, x0, y0, x1, y1, rot=0):
    a, b = m(x0, y0), m(x1, y1)
    e = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(a[0]), Inches(a[1]), Inches(b[0] - a[0]), Inches(b[1] - a[1]))
    e.fill.background(); e.line.color.rgb = RED; e.line.width = Pt(2.75); e.rotation = rot; e.name = 'Red circle'
    e.shadow.inherit = False


def arrow(s, m, x0, y0, x1, y1):
    a, b = m(x0, y0), m(x1, y1)
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(a[0]), Inches(a[1]), Inches(b[0]), Inches(b[1]))
    c.line.color.rgb = RED; c.line.width = Pt(2.25); c.name = 'Red arrow'
    st = c._element.find(qn('p:style'))
    if st is not None: st.find(qn('a:effectRef')).set('idx', '0')
    ln = c.line._get_or_add_ln(); te = etree.SubElement(ln, qn('a:tailEnd')); te.set('type', 'triangle')


def note(s, m, px, py, w, t, size=16, h=0.3):
    a = m(px, py)
    tb = text(s, a[0], a[1], w, h, t, size, RED, True, log=False); tb.name = 'Red note'
    LOG[cur] += [f'Annotation (red): {t}'.replace('\n', ' '), '']


def foot(s, t):
    tb = s.shapes.add_textbox(Inches(0.6), Inches(7.06), Inches(8), Inches(0.28)); tb.name = 'Cell ref'
    rich(frame(tb).paragraphs[0], t, 12, GREY)
    LOG[cur] += [f'Footer: {t}', '']


def excerpt(s, y):
    text(s, 0.6, y, 4, 0.22, 'abbreviated excerpt', 13, GREY)


T = [c[0] for c in CLIPS]

# 1 -------------------------------------------------------------------------
s = start(1)
import math
arc = [(0.6 + 11.2 * t / 40, 1.9 - 1.25 * math.sin(math.pi * 0.62 * t / 40) + 0.0) for t in range(41)]
dashed(s, arc, RGBColor(0x8F, 0xB8, 0xDC), 2.5)
plane(s, arc[-1][0] + 0.35, arc[-1][1] + 0.1, 0.85, 12, WHITE)
title(s, T[0], 46, y=2.45, h=1.0)
text(s, 0.6, 3.45, 11, 0.5, 'CSE 158 / 258, Assignment 2', 22, RGBColor(0xB9, 0xD3, 0xEA))
text(s, 0.6, 4.55, 12.1, 1.7, '23,044 airline reviews, 497 airlines, 2002 to 2023 (airlinequality.com, via Kaggle)\n'
     '**Task 1:** predict the yes/no recommendation from the review and flight details\n'
     '**Task 2:** which service ratings go with the verdict and the overall score?', 23, WHITE)

# 2
s = start(2); title(s, T[1])
text(s, 0.6, 1.35, 6.0, 0.4, 'Task 1: predict yes / no', 22, bold=True)
bullets(s, 0.6, 1.9, 5.9, 2.0, ['Allowed context: airline, cabin, traveller type, route, aircraft, verified',
        'Allowed text: title + body (leading verification tags stripped)', 'Date only orders the temporal split'], 20, 6)
text(s, 7.0, 1.35, 5.7, 0.4, 'Task 2: describe associations', 22, bold=True)
bullets(s, 7.0, 1.9, 5.7, 2.0, ['All seven service sub-ratings are model inputs here',
        'L2 logistic (verdict) and Ridge (overall score), standardized', 'Compare cabins and trip types'], 20, 6)
code(s, 0.6, 4.05, 12, ['def task1_inputs(df, feature_cols):', '    cols = list(feature_cols)',
     '    assert_no_task1_leakage(cols)            # raises if a rating is in the list',
     '    return select_task1_dataframe(df)[cols]  # drops every forbidden column'], 18)
excerpt(s, 5.54)
box(s, 0.6, 5.85, 12.1, 0.8, 'Task 1 never sees the verdict, the overall score, the seven sub-ratings, or anything built from them.', 20)
foot(s, 'workbook cell 3, In [2], abbreviated excerpt (docstring and type annotations cut, comments added)')

# 3
s = start(3); title(s, T[2])
table(s, 0.6, 1.4, [2.6, 1.5, 1.6, 1.5, 4.9], [
    ['Split (65/15/20)', 'Train', 'Validation', 'Test', 'Yes rate (train / val / test)'],
    ['Stratified', '14,978', '3,457', '4,609', '33.8% / 33.8% / 33.8%'],
    ['Temporal', '14,978', '3,457', '4,609', '38.8% / 25.8% / 23.8%']], 20, 0.55)
bullets(s, 0.6, 3.5, 12, 3.2, [
    'Duplicates are removed before splitting: same airline + full text, then same normalized body',
    'No review appears in two splits (the notebook asserts this)',
    'Vocabulary, IDF, encoders and scalers are fit on train only. Validation picks settings.',
    'Temporal test runs 2023-02-15 to 2023-07-27'], 22, 12)

# 4
s = start(4); title(s, T[3])
text(s, 0.6, 1.35, 12, 0.6, '23,171 raw rows, 23,044 after removing 127 duplicates', 28, bold=True)
bullets(s, 0.6, 2.4, 12, 4, [
    'Kaggle “Airline Reviews” file, scraped from airlinequality.com',
    'People chose to write these, and the file keeps at most 100 per airline',
    '33.8% recommend',
    'Cleaning: parse ordinal dates (“1st”, “22nd”), ratings to numbers, blank categories to “Unknown”',
    'We strip the leading verification tags (“Trip Verified |”, “Not Verified |”)'], 22, 14)

# 5
s = start(5); title(s, T[4])
table(s, 0.6, 1.4, [3.1, 2.9, 2.9, 2.9], [
    ['Mean sub-rating (1 to 5)', 'stored 1, “no”', 'stored 1, “yes”', 'stored 9, “yes”'],
    ['Reviews', '9,319', '2,264', '1,758'],
    ['Cabin staff', '1.68', '4.86', '4.67'],
    ['Value for money', '1.18', '4.68', '4.46']], 20, 0.52)
bullets(s, 0.6, 3.85, 12, 3, [
    'Share of “yes”: 1.4% for a stored 2, 19.6% for a stored 1, 99.5% for a stored 9',
    '2,046 of the “1 + yes” rows are checkable, meaning at least three filled-in sub-ratings. 93.7% of those average 4 or more (0.7% average 2 or less).',
    'Repair: set all 2,264 “1 + yes” rows to 10. Mean rating goes from 3.14 to 4.06.',
    'The rule reads the verdict, so the repaired column stays out of Task 1. We keep both versions.'], 21, 10)

# 6
s = start(6); title(s, T[5])
fig(s, 'eda_missingness_and_ratings.png', 0.45, 1.1, w=12.4, cell='Cell 16, In [8]')
text(s, 0.6, 5.65, 12.1, 1.2, 'Ground service is blank in 82.4% of 2002–2015 reviews and 8.0% of 2020–2023 reviews.\n'
     'Task 2 fills blanks with the median and adds a missing flag. A score of 0 counts as blank.', 20)

# 7
s = start(7); title(s, T[6])
m = fig(s, 'eda_segments_verified.png', 0.4, 1.15, w=12.5, cell='Cell 16, In [8]')
ellipse(s, m, 85, 487, 362, 586, -2)
arrow(s, m, 455, 536, 372, 536)
note(s, m, 462, 494, 1.3, 'no cabin\nfilled in', 14, 0.5)
text(s, 0.6, 5.65, 12.1, 0.9, 'Business 54.4%, First 58.1%, Economy 32.9%. The 988 blank-cabin reviews: 3.2%.\n'
     'Median length is 118 words for “no” and 86 for “yes”.', 20)

# 8
s = start(8); title(s, T[7])
table(s, 0.6, 1.45, [4.8, 2.1, 2.1, 2.1], [
    ['Temporal test subset', 'Reviews', 'Airlines', 'Yes rate'],
    ['Airline seen in training', '1,816', '180', '30.9%'],
    ['Airline not in training', '2,793', '47', '19.3%']], 22, 0.58)
text(s, 0.6, 3.7, 3.2, 1.2, '60.6%', 66, RED, True, anchor=MSO_ANCHOR.MIDDLE)
text(s, 4.0, 3.75, 8.5, 1.1, 'of the later test reviews are from airlines with no training reviews at all', 24, anchor=MSO_ANCHOR.MIDDLE)
bullets(s, 0.6, 5.25, 12, 1.5, ['151 airlines sit at the 100-review cap. All of Lufthansa’s reviews are from 2023.',
        'So the time period and the airline mix both change'], 22, 8)

# 9
s = start(9); title(s, T[8])
table(s, 0.6, 1.3, [2.9, 5.2, 4.0], [
    ['Model', 'What it does', 'What it misses'],
    ['Majority', 'p = training yes rate', 'can’t rank reviews'],
    ['Smoothed airline rate', '(yes + k × global rate) / (n + k), per airline', 'new airline gets the global rate'],
    ['Metadata bias', 'sigmoid(intercept + context biases)', 'additive only'],
    ['Airline × segment LF', 'biases + dot product of learned vectors', 'needs data for each group'],
    ['TF-IDF + logistic', 'review words and adjacent pairs', 'limited word order'],
    ['Hybrid (ours)', 'logistic on text + context + lexicon', 'one penalty for all blocks']], 19, 0.6, left=3)
text(s, 0.6, 5.85, 12, 0.5, 'The three logistic regressions minimize  C × summed log loss + ½ ‖w‖²', 22)

# 10
s = start(10); title(s, T[9])
text(s, 0.6, 1.2, 12, 0.6, 'p(airline a, segment s) = sigmoid(α + bₐ + bₛ + γₐ · γₛ)        segment = cabin × traveller type', 23)
code(s, 0.6, 1.85, 12, [
    'err = pred - y[idx]  # d(logloss)/d(score)',
    'self.alpha   -= self.lr * err',
    'self.b_a[ai] -= self.lr * (err + self.reg * self.b_a[ai])',
    'self.b_s[si] -= self.lr * (err + self.reg * self.b_s[si])',
    'p_old = self.P[ai].copy()',
    'self.P[ai]   -= self.lr * (err * self.Q[si] + self.reg * self.P[ai])',
    'self.Q[si]   -= self.lr * (err * p_old      + self.reg * self.Q[si])'], 17)
bullets(s, 0.6, 4.55, 12, 2.3, [
    'Minimize Σ [log loss + (μ/2)(bₐ² + bₛ² + ‖γₐ‖² + ‖γₛ‖²)], penalty applied once per review',
    'Unseen airline: intercept + segment bias',
    'Non-convex. Cost grows with epochs × reviews × factors.',
    'Validation log loss without / with factors: 0.533 / 0.529 (stratified), 0.542 / 0.524 (temporal)'], 20, 6)
foot(s, 'workbook cell 28, In [12] (spacing lined up)')

# 11
s = start(11); title(s, T[10])
text(s, 0.6, 1.25, 5.8, 0.4, 'TF-IDF + logistic', 22, bold=True)
bullets(s, 0.6, 1.75, 5.8, 1.7, ['Unigrams + bigrams, up to 50,000 terms', 'Log counts × smoothed train IDF, L2 normalized',
        'Readable weights, word order stops at bigrams'], 19, 4)
text(s, 6.9, 1.25, 5.8, 0.4, 'Hybrid', 22, bold=True)
bullets(s, 6.9, 1.75, 5.8, 1.7, ['[ one-hot context | TF-IDF | lexicon ], stacked sparse', 'Lexicon: length, exclamations, 5 word lists, standardized',
        'Same logistic loss, one penalty for everything'], 19, 4)
code(s, 0.6, 3.7, 12.1, [
    'cat = X_df[self.cat_cols]',
    'blocks.append(self.encoder.fit_transform(cat) if fit else self.encoder.transform(cat))',
    'blocks.append(self.vectorizer.fit_transform(texts) if fit else self.vectorizer.transform(texts))',
    'dom = extract_domain_features(X_df, self.text_col)',
    'dom = self.scaler.fit_transform(dom) if fit else self.scaler.transform(dom)',
    'blocks.append(csr_matrix(dom))',
    'return hstack(blocks).tocsr()'], 15)
excerpt(s, 5.75)
text(s, 0.6, 6.1, 12, 0.85, 'Overall score: Ridge, minimize Σ(r − wᵀx − b)² + α‖w‖². Tuned on validation RMSE, clipped to 1–10.', 20)
foot(s, 'workbook cell 26, In [11], abbreviated excerpt of _build_features (X_df/texts/blocks setup and use_* checks cut)')

# 12
s = start(12); title(s, T[11])
table(s, 0.6, 1.35, [4.0, 2.0, 2.0, 2.0, 2.0], [
    ['Validation log loss', 'Strat., removed', 'Strat., kept', 'Temp., removed', 'Temp., kept'],
    ['TF-IDF + LR', '0.215', '0.205', '0.159', '0.145'],
    ['Hybrid', '0.186', '0.172', '0.158', '0.141']], 19, 0.52, hi=None)
text(s, 0.6, 3.2, 12, 0.8, '“I would **not** recommend”  and  “I would recommend”   both become   `recommend`', 25)
bullets(s, 0.6, 4.15, 12, 2.7, [
    'sklearn’s list drops: not, no, never, nor, cannot, none, nothing, would',
    'Text models pick C = 16. Latent factors pick K = 4 (stratified) and 8 (temporal).',
    'Metadata model keeps route and aircraft. Hybrid is better without them.',
    'Leakage audit: shuffle or delete all ratings and the label, predictions change by exactly 0'], 21, 8)


def results(n, sub, rows, extra):
    s = start(n); title(s, T[n - 1])
    text(s, 0.6, 1.1, 12, 0.4, sub, 20, GREY)
    table(s, 0.6, 1.65, [3.3, 1.8, 1.8, 1.8, 3.4], [['Model', 'ROC AUC', 'PR AUC', 'Log loss', 'Macro-F1 @ val cutoff']] + rows, 22, 0.6, hi=1)
    text(s, 0.6, 6.05, 12.1, 0.8, extra, 20)


res = json.load(open('models/results_summary.json', encoding='utf8'))['task1_test']
NAMES = {'Hybrid (Meta+TFIDF+Lex)': 'Hybrid', 'TF-IDF + LR': 'TF-IDF + LR', 'Metadata Bias (LR)': 'Metadata bias',
         'Airline-Segment LF': 'Airline × segment LF', 'Airline Rate': 'Airline rate', 'Majority': 'Majority'}


def rows_for(split):
    d = {r['model']: r for r in res[split]}
    return [[lab] + [f"{d[k][c]:.3f}" for c in ('roc_auc', 'pr_auc', 'log_loss', 'f1_macro_at_val_threshold')] for k, lab in NAMES.items()]


results(13, '4,609 test reviews, 33.8% recommend', rows_for('stratified'),
        'Cutoff picked on validation (hybrid: 0.50). Accuracy, Brier and ECE are in the workbook.')
results(14, '4,609 test reviews, 23.8% recommend', rows_for('temporal'),
        'Airline rate: 77.6% accuracy, but always saying “no” gets 76.2%. '
        'Its macro-F1 is 0.566 at a 0.50 cutoff and 0.610 at the validation cutoff.')

# 15
s = start(15); title(s, T[14])
fig(s, 'eval_calibration_curves.png', 0.5, 1.1, w=12.3, cell='Cell 40, In [19]')
text(s, 0.6, 6.15, 11.6, 0.75, 'ROC AUC ranks, PR AUC looks at the “yes” side, log loss punishes confident misses. '
     'ECE on the later test: majority 0.149, airline rate 0.139, text models 0.011 and 0.014.', 18)

# 16
s = start(16); title(s, T[15])
text(s, 0.6, 1.1, 12, 0.4, 'Hybrid minus the other model, × 100, with 95% paired bootstrap interval', 20, GREY)
table(s, 0.6, 1.65, [3.6, 4.1, 4.1], [
    ['', 'Stratified', 'Temporal'],
    ['vs text, ROC AUC', '+1.12  [0.80, 1.44]', '+0.16  [−0.02, 0.34]'],
    ['vs text, PR AUC', '+2.31  [1.65, 2.93]', '+0.06  [−0.22, 0.32]'],
    ['vs text, log loss', '−4.39  [−5.60, −3.24]', '−0.29  [−0.71, 0.15]'],
    ['vs text, macro-F1', '+1.99  [1.31, 2.74]', '+0.53  [−0.03, 1.04]'],
    ['vs metadata, ROC AUC', '+13.72  [12.54, 14.74]', '+21.20  [19.47, 22.91]']], 21, 0.58)
text(s, 0.6, 5.18, 12, 0.3, 'Macro-F1 uses the 0.50 cutoff. (Slides 13 and 14 use validation cutoffs.)', 15, GREY)
box(s, 0.6, 5.55, 11.8, 0.95, 'On the later test, all four intervals against plain text include zero. '
    'The gap to metadata doesn’t go away on either split.', 21)

# 17
s = start(17); title(s, T[16])
table(s, 0.6, 1.35, [4.2, 2.4, 2.4], [
    ['Test log loss', 'Stratified', 'Temporal'],
    ['Text only (hybrid’s settings)', '0.224', '0.151'],
    ['Text + lexicon', '0.225', '0.151'],
    ['Text + metadata', '0.178', '0.147'],
    ['Full hybrid', '0.180', '0.148']], 20, 0.5)
bullets(s, 0.6, 4.15, 12.1, 2.8, [
    'Adding the lexicon to text: +0.0011 (stratified) and +0.0007 (temporal), so slightly worse',
    '**196 blank-cabin reviews (4.3% of the stratified test) are 79% of the hybrid’s log-loss gain over tuned TF-IDF**',
    'On those rows, text alone scores 0.979 and the hybrid 0.160. 153 of them are from 2008 or earlier.',
    'Where cabin is filled in: −0.010 [−0.017, −0.002]. The temporal test has no blank cabins.'], 21, 8)

# 18
s = start(18); title(s, T[17])
fig(s, 'eval_rating_regression.png', 0.5, 1.04, w=12.3, cell='Cell 49, In [23]')
table(s, 0.6, 4.45, [2.8, 2.3, 2.3, 2.3, 2.3], [
    ['RMSE (R²)', 'Repaired, strat.', 'Repaired, temp.', 'Stored, strat.', 'Stored, temp.'],
    ['Global mean', '3.42 (0.00)', '3.46 (−0.14)', '2.89 (0.00)', '2.69 (−0.21)'],
    ['Airline mean', '3.03 (0.21)', '3.31 (−0.05)', '2.68 (0.14)', '2.62 (−0.15)'],
    ['Metadata Ridge', '2.96 (0.25)', '3.23 (0.00)', '2.63 (0.17)', '2.54 (−0.07)'],
    ['TF-IDF Ridge', '1.61 (0.78)', '1.52 (0.78)', '2.09 (0.48)', '1.88 (0.41)']], 17, 0.39, hi=4)
text(s, 0.6, 6.52, 11.6, 0.4, 'Test n = 4,458 / 4,609. The repair uses the verdict, so part of the repaired-target gain is built in.', 18)

# 19
s = start(19); title(s, T[18])
m = fig(s, 'eval_volume_tiers.png', 0.45, 1.1, w=12.4, cell='Cell 55, In [26]')
ellipse(s, m, 1902, 506, 1962, 566, 0)
arrow(s, m, 1590, 500, 1893, 536)
note(s, m, 1148, 476, 2.75, 'Airline-rate ROC AUC = 0.500', 15, 0.28)
text(s, 0.6, 5.55, 12.1, 1.3, 'Unseen airlines, temporal ROC AUC: airline rate 0.500, metadata 0.744, TF-IDF 0.966, hybrid 0.969\n'
     'Business Class vs Economy (hybrid ROC AUC): 0.962 vs 0.978 stratified, 0.962 vs 0.975 temporal\n'
     'Cheating reference, 7 sub-ratings only: 0.983 / 0.986', 19)

# 20
s = start(20); title(s, T[19])
fig(s, 'eval_top_ngrams.png', 0.55, 1.05, w=12.2, cell='Cell 67, In [30]')
text(s, 0.6, 6.6, 11.5, 0.4, '“not” −11.7, “never” −8.9, but “not bad” +4.9. These are fitted weights inside one model.', 19)

# 21
s = start(21); title(s, T[20])
fig(s, 'task2_subrating_correlation.png', 0.3, 1.15, h=5.6, cell='Cell 70, In [31]')
text(s, 7.5, 1.35, 5.3, 0.4, 'Coefficient per standard deviation', 20, bold=True)
table(s, 7.5, 1.9, [2.1, 1.5, 1.7], [
    ['Sub-rating', 'Log-odds', 'Rating points'],
    ['Value for money', '+2.39', '+1.98'],
    ['Ground service', '+1.07', '+0.69'],
    ['Cabin staff', '+0.81', '+0.31']], 18, 0.5, hi=1)
bullets(s, 7.5, 4.25, 5.3, 2.5, [
    'n = 23,044 (verdict), 22,296 (repaired rating)',
    'Correlations run from 0.62 to 0.81',
    'Stored rating: food −0.15, seat −0.11. Repaired: +0.25, +0.21',
    'Associations from one form, not effects'], 19, 8)

# 22
s = start(22); title(s, T[21])
m = fig(s, 'task2_drivers_cabin_type.png', 0.45, 1.04, w=12.4, cell='Cell 76, In [34]')
ellipse(s, m, 455, 247, 762, 349, -1)
arrow(s, m, 822, 298, 772, 298)
note(s, m, 830, 262, 1.9, 'Economy is right\nof Business', 15, 0.5)
text(s, 0.6, 6.22, 11.6, 0.75, 'Ground service, Business − Economy: verdict −0.455 [−0.730, −0.118], rating −0.214 [−0.324, −0.110]\n'
     'Business − leisure trips (pooled): rating −0.232 [−0.357, −0.109]', 18)

# 23
s = start(23); title(s, T[22])
table(s, 0.6, 1.3, [4.6, 4.2, 1.7], [
    ['Mean of at least 3 sub-ratings', 'Disagrees with the verdict', 'Share'],
    ['High (4 or more)', '68 of 4,455 say “no”', '1.5%'],
    ['Low (2 or less)', '62 of 9,045 say “yes”', '0.7%']], 20, 0.5)
text(s, 0.6, 3.1, 12, 0.4, 'Air Canada rouge, average sub-rating 4.0, recommended: no', 20, bold=True)
box(s, 0.6, 3.6, 12.1, 2.1, '“I’m clearly owed a refund” Ground and flight crews were excellent. Flight was efficient and comfortable. '
    'But I’ll never fly Air Canada (Rouge or otherwise) again. This was originally a BOS-YYT itinerary via YUL. 11 hrs before [...] '
    'but have no idea how much or whether I’ll see it in days or months. Nobody takes responsibility. '
    'It’s a shame, because the flight experience itself was lovely. But this airline is a mess.', 20)
text(s, 0.6, 5.95, 12, 0.7, 'High scores but “no”: 51.5% mention delays/cancellations and 14.7% fees/refunds (26.9% and 5.4% for high scores with “yes”)', 18)
foot(s, 'workbook cells 83 and 84, In [38] and In [39]')

# 24
s = start(24); title(s, T[23])
text(s, 0.6, 1.2, 5.9, 0.75, 'Dniproavia, 2011 (stratified test)\np(yes) = 0.996, recorded: **no**', 20)
box(s, 0.6, 2.05, 5.9, 2.75, '“Airport check-in was fast and polite. Plane was pretty old Embraer with tight legroom. Catering consisted of tea coffee water '
    'all looked and smelled uninspiring. The crew was young and nice. Ticket price was a good deal. Flight was on time. Ok for 50 min flight.”', 18)
text(s, 6.8, 1.2, 5.9, 0.75, 'ITA Airways, 2023 (temporal test)\np(yes) = 0.001, recorded: **yes**', 20)
box(s, 6.8, 2.05, 5.9, 2.75, '“do not fly with them if you can avoid it” Simply the worst customer experience. [...] Either way, do not fly with them if you can avoid it. '
    'Any of the low cost airlines that operate inside Italy far exceed the experience with ITA.', 18)
bullets(s, 0.6, 5.15, 12, 1.7, ['Stratified hybrid at 0.50: 133 false positives, 171 false negatives out of 4,609',
        'Repaired scores of 5–7: 556 of 4,458 rated test reviews, 133 of the 304 errors (43.8%)',
        'We kept the recommendation labels as recorded'], 21, 6)
foot(s, 'workbook cells 87 and 88, In [40] and In [41]')

# 25
s = start(25); title(s, T[24])
table(s, 0.6, 1.35, [2.8, 5.6, 3.7], [
    ['Study', 'Data and task', 'Reported'],
    ['Lucini et al. (2020)', '55k+ airline reviews, 27 LDA topics, recommendation', '79.95% accuracy (direction only)'],
    ['Roumeliotis et al. (2025)', '6,000 rows of this same CSV, star rating from text', '~29–33% accuracy (other target)'],
    ['Sezgen et al. (2019)', '5,000+ TripAdvisor reviews, LSA', 'satisfaction themes'],
    ['Brochado et al. (2019)', '1,200 TripAdvisor reviews, Leximancer', 'themes linked to value scores'],
    ['Ours', '23,044 reviews, yes/no from text + context', '93.4% / 95.3% accuracy (hybrid)']], 18, 0.62, left=3, hi=5)
text(s, 0.6, 5.5, 12.1, 1.2, 'Different data, period and protocol, so this isn’t a like-for-like win.\n'
     'Value for money and staff show up across studies. Ground service is second for us.', 21)

# 26
s = start(26); title(s, T[25])
bullets(s, 0.6, 1.35, 12.1, 2.6, [
    '**McAuley et al. 2012:** aspect ratings move together. Ours correlate 0.62 to 0.81.',
    '**Wang et al. 2010 (LARA):** infer aspect scores from review text and the overall rating. Could fill our blank fields.',
    '**Koren et al. 2009:** biases + factors. For us the biases do nearly all of it.',
    '**HFT 2013:** text + ratings, but predicts unseen user–item ratings. We read the review we score.'], 21, 8)
text(s, 0.6, 3.95, 12, 0.4, 'Limits', 22, bold=True)
bullets(s, 0.6, 4.45, 12.1, 1.3, [
    'Volunteered, capped reviews. Some labels look wrong. The 10s are our inference.',
    'Task 2 is associations from one form, not effects'], 21, 6)
box(s, 0.6, 5.75, 12.1, 0.85, 'The review text carries most of the verdict signal on both splits.', 22)

# notes ---------------------------------------------------------------------
def mmss(x): x = round(x); return f'{x//60:02d}:{x%60:02d}'


tcur = 0.0
TIMES = []
for t, x in CLIPS:
    d = len(x.split()) / 3.0 + 1.0
    TIMES.append((round(tcur), round(tcur + d))); tcur += d
for i, (t, x) in enumerate(CLIPS, 1):
    a, b = TIMES[i - 1]
    ev = ', '.join(CUES[i]['evidence'])
    n = f'Clip {i:02d}, {mmss(a)}–{mmss(b)}\nWorkbook: {ev}\n' + ''.join(re.sub(r'\*\*|`', '', c) + '\n' for c in CUES[i]['cues']) + '\n' + x
    if i in SOURCES: n += '\n\n' + SOURCES[i]
    prs.slides[i - 1].notes_slide.notes_text_frame.text = n
prs.save('presentation/slides.pptx')
json.dump({'log': LOG, 'times': TIMES, 'total': tcur}, open(HERE + '/log.json', 'w', encoding='utf8'))
print('saved', mmss(tcur), sum(len(x.split()) for _, x in CLIPS))
