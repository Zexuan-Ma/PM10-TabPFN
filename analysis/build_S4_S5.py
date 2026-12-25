from __future__ import annotations
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from common_analysis import WS, OUT, MAIN, BASE, paired, describe, DISPLAY, MODELS, scopes, BOOTSTRAP_SEED
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

DEST=WS/'outputs/20261122/SI_Tables_S4_S5'
QA=WS/'work/SI_Tables_S4_S5_20261122'
DEST.mkdir(parents=True,exist_ok=True); QA.mkdir(parents=True,exist_ok=True)
NAMES={'tabpfn':'TabPFN-3','xgboost':'XGBoost','catboost':'CatBoost','rf':'RF'}
SOURCES=['Road traffic','Biomass burning','Crustal','Industrial','Secondary nitrate','Secondary sulfate','Heavy fuel oil','Sea-salt']
PCTS=[10,30,50,70,100]
E2=MAIN[MAIN.phase.eq('budget')].copy()
SUM=scopes(E2, ['model', 'training_percent'])
REPEAT=pd.read_csv(WS/'outputs/20261120/requested_two_tables/Table2_E2_four_models_results_and_dates.csv',low_memory=False)
SIGMA=pd.read_csv(WS/'outputs/20261120/requested_two_tables/Table1_sigma_hist_86_tasks.csv')
audit={'files':{},'unit':'stored target scale; physical unit not established','expected_failed_TabPFN30_tasks':35}
records={}

def f(x,d=3):
    return f'{float(x):.{d}f}' if pd.notna(x) else 'NA'
def iv(a,b,d=3):return f'{f(a,d)}–{f(b,d)}'
def mi(r):return f"{f(r.test_nMAE_median)} [{iv(r.test_nMAE_q25,r.test_nMAE_q75)}]"
def ci(r):return f"{f(r.test_nMAE_mean)} [{iv(r.test_nMAE_CI_low,r.test_nMAE_CI_high)}]"
def source(s):return DISPLAY.get(s,s)
def text(d,txt,size=10,bold=False,style=None):
    p=d.add_paragraph(style=style)
    p.paragraph_format.space_after=Pt(5)
    p.paragraph_format.line_spacing=1.03
    r=p.add_run(txt);r.font.size=Pt(size);r.bold=bold
    return p

def new_doc(number,title):
    d=Document();s=d.sections[0]
    s.page_width=Inches(8.5);s.page_height=Inches(11)
    s.left_margin=s.right_margin=Inches(.65)
    s.top_margin=s.bottom_margin=Inches(.6)
    s.header_distance=s.footer_distance=Inches(.25)
    for sty in ['Normal','Title','Heading 1','Heading 2','Caption','Header','Footer']:
        st=d.styles[sty];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
        st.font.size=Pt(10)
        st.paragraph_format.space_before=Pt(0);st.paragraph_format.space_after=Pt(5)
        for b in st.element.xpath('./w:pPr/w:pBdr'):b.getparent().remove(b)
    d.styles['Title'].font.size=Pt(13);d.styles['Title'].font.bold=True
    d.styles['Title'].paragraph_format.keep_with_next=True
    h=s.header.paragraphs[0];h.text=f'Table {number}  |  Supporting Information';h.runs[0].font.size=Pt(8.5)
    p=s.footer.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(f'{number}–')
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');p._p.append(fld)
    d.core_properties.title=f'Table {number} {title}';d.core_properties.author=''
    d.core_properties.last_modified_by='';d.core_properties.comments=''
    return d

def page(d,title,new=True):
    if new:d.add_page_break()
    text(d,title,12,True,'Title')

def table(d,headers,rows,widths,font=9.5):
    t=d.add_table(rows=1,cols=len(headers));t.autofit=False
    for c,w in zip(t.columns,widths):c.width=Inches(w)
    pr=t._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for side in ['top','left','bottom','right','insideH','insideV']:
        el=OxmlElement('w:'+side);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
    pr.append(borders)
    margins=OxmlElement('w:tblCellMar')
    for side,v in [('top',20),('bottom',20),('left',45),('right',45)]:
        el=OxmlElement('w:'+side);el.set(qn('w:w'),str(v));el.set(qn('w:type'),'dxa');margins.append(el)
    pr.append(margins)
    repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for i,row in enumerate([headers]+rows):
        rr=t.rows[0] if i==0 else t.add_row()
        no=OxmlElement('w:cantSplit');rr._tr.get_or_add_trPr().append(no)
        for j,(cell,val,w) in enumerate(zip(rr.cells,row,widths)):
            cell.width=Inches(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.space_before=Pt(0)
            p.paragraph_format.line_spacing=1.0
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
            r=p.add_run(str(val));r.font.name='Times New Roman';r.font.size=Pt(font if i else min(font,9.5));r.bold=(i==0)
            if i==0:
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'EFEFEF');cell._tc.get_or_add_tcPr().append(shade)
    d.add_paragraph().paragraph_format.space_after=Pt(0)
    return t

def note(d,txt):return text(d,txt,9)

common=('nMAE is MAE divided by the population standard deviation of the reference contribution in the complete historical training set (ddof = 0); the denominator is fixed across conditions. '
        'For 10–70% labels, metrics are averaged over 10 archived historical sampling selections (seeds 42–51), with model seed 42. '
        'At 100%, metrics are averaged over the 10 experiment 1 model seeds (42–51). The later-period test observations are identical across conditions.')
uncertainty=('Overall summaries first average available source categories within each monitoring site and then give all 16 sites equal weight. '
             'Source summaries give equal weight to sites with that source. Median, Q1, Q3 and range describe these site values after averaging repetitions. '
             f'IQR = Q3 − Q1. Mean confidence intervals are percentile intervals from 5,000 bootstrap resamples with monitoring sites as the resampling unit (seed {BOOTSTRAP_SEED}). '
             'Paired contrasts use the same resampled sites for both conditions. Intervals are pointwise and are not adjusted for multiple comparisons.')
unitnote='MAE_raw is retained in the stored target scale. Its physical unit has not been established; no conversion to ng/m³ or µg/m³ is applied.'

# S4 A Overall statistics and endpoint harmonisation
d=new_doc('S4','Historical PMF label learning curves for four models')
page(d,'Table S4 Historical PMF label learning curves for four models',False)
text(d,'A  Overall performance and harmonisation of the full history reference',11,True)
note(d,common)
rows=[]
for m in MODELS:
    for p in PCTS:
        r=SUM[(SUM.model==m)&(SUM.training_percent==p)&(SUM.scope=='overall')].iloc[0]
        rows.append([NAMES[m] if p==10 else '',f'{p}%',ci(r),mi(r),f(r.test_nMAE_IQR),f(r.test_MAE_mean,2)])
table(d,['Model','Labels','Mean nMAE\n[95% CI]','Median nMAE\n[Q1–Q3]','IQR','Mean\nMAE_raw'],rows,[.82,.45,1.85,1.85,.58,1.65],9.5)
note(d,uncertainty)
text(d,'Original seed 42 reference compared with the harmonised 10 seed reference',10,True)
shifts=[]
for m in MODELS:
    orig=REPEAT[(REPEAT.model==m)&(REPEAT.training_percent==100)].groupby('site').nMAE_original_E2_seed42.mean().mean()
    ten=SUM[(SUM.model==m)&(SUM.training_percent==100)&(SUM.scope=='overall')].iloc[0].test_nMAE_mean
    shifts.append([NAMES[m],f(orig,6),f(ten,6),f(orig-ten,9)])
table(d,['Model','Original seed 42','10 seed mean','Seed 42 minus 10 seed mean'],shifts,[1.1,1.6,1.6,2.9],9.5)
note(d,'The largest absolute difference in the overall mean is 0.000945529 (RF), which is <0.001. '+unitnote)
records['S4_overall_rows']=20;records['S4_endpoint_rows']=4

# S4 B Paired contrasts and descriptive lowest tested fractions
page(d,'Table S4 continued')
text(d,'B  Paired overall contrasts and comparison with full history tree models',11,True)
contrastrows=[]
for m in MODELS[1:]:
    for p in PCTS:
        rr=paired(E2[(E2.model=='tabpfn')&(E2.training_percent==p)],E2[(E2.model==m)&(E2.training_percent==p)],label=f'TabPFN-3 minus {NAMES[m]}')
        r=rr[(rr.scope=='overall')&(rr.metric=='test_nMAE')].iloc[0]
        contrastrows.append([NAMES[m] if p==10 else '',f'{p}%',f(r['mean']),iv(r.CI_low,r.CI_high)])
table(d,['Comparator','Labels for both models','Mean paired difference\nin nMAE','95% CI'],contrastrows,[1.1,1.2,2.2,2.7],10)
note(d,'Contrasts are TabPFN-3 minus the comparator at the same label fraction. Negative values favour TabPFN-3. A mean below zero alone does not establish statistical superiority. '+uncertainty)
text(d,'Lowest tested TabPFN label fraction with a mean below each full history comparator',10.5,True)
benchrows=[]
for s in ['ALL']+SOURCES:
    scope='overall' if s=='ALL' else 'source'
    ss=SUM[(SUM.scope==scope)&(SUM.source==s)]
    row=['Overall' if s=='ALL' else source(s)]
    for m in MODELS[1:]:
        full=ss[(ss.model==m)&(ss.training_percent==100)].iloc[0].test_nMAE_mean
        passrows=ss[(ss.model=='tabpfn')&(ss.test_nMAE_mean<full)]
        p=int(passrows.training_percent.min()) if len(passrows) else None
        row.append(f'{p}% / {f(full)}' if p else f'Not reached / {f(full)}')
    benchrows.append(row)
table(d,['Source category','Full XGBoost','Full CatBoost','Full RF'],benchrows,[1.65,1.85,1.85,1.85],9.5)
note(d,'Cells give the lowest tested TabPFN-3 fraction / the full-history comparator mean nMAE. These are descriptive comparisons of means, not equivalence tests or independently validated adequacy thresholds. Full-history comparators use 10 model seeds. At 30%, TabPFN-3 is below all three full-history comparators overall and in seven of eight source categories; biomass burning requires 50% to fall below full-history XGBoost and CatBoost.')
records['S4_same_fraction_paired_rows']=len(contrastrows);records['S4_benchmark_rows']=len(benchrows)

# S4 C Eight source-specific pages
for si,s in enumerate(SOURCES):
    page(d,'Table S4 continued')
    n=E2[E2.source==s].site.nunique()
    text(d,f'C{si+1}  {source(s)} across {n} monitoring sites',11,True)
    rows=[]
    for m in MODELS:
        for p in PCTS:
            r=SUM[(SUM.model==m)&(SUM.training_percent==p)&(SUM.scope=='source')&(SUM.source==s)].iloc[0]
            v=E2[(E2.model==m)&(E2.training_percent==p)&(E2.source==s)].test_nMAE
            rows.append([NAMES[m] if p==10 else '',f'{p}%',ci(r),mi(r),iv(v.min(),v.max()),f(r.test_MAE_mean,2)])
    table(d,['Model','Labels','Mean nMAE\n[95% CI]','Median nMAE\n[Q1–Q3]','Site nMAE\nrange','Mean\nMAE_raw'],rows,[.82,.45,1.75,1.75,1.2,1.23],10)
    note(d,'Definitions, repetition schemes and bootstrap settings are as in parts A and B. Range is the minimum–maximum nMAE across monitoring sites. Brackets after a median contain Q1–Q3. '+unitnote)
records['S4_source_rows']=160
path4=DEST/'Table_S4_Four_Model_Historical_Label_Learning_Curves.docx';d.save(path4)
audit['files']['S4']={'path':str(path4),'tables':len(d.tables),'planned_pages':10}

# S5 A Threshold counts for all 4 models, sources and pooled tasks
d=new_doc('S5','Accuracy threshold and seasonal coverage sensitivity analyses')
for im,m in enumerate(MODELS):
    if im%2==0:
        page(d,'Table S5 Accuracy threshold and seasonal coverage sensitivity analyses' if im==0 else 'Table S5 continued',im!=0)
        note(d,'Cells give passing-task counts in this order: nMAE ≤0.15 / nMAE ≤0.20 / nMAE ≤0.25 / joint nMAE ≤0.20 and R² ≥0.75. N is the number of eligible tasks. These are exploratory evaluation criteria, not regulatory or externally validated monitoring standards.')
    text(d,f'A{im+1}  Threshold attainment for {NAMES[m]}',11,True)
    rows=[]
    for s in ['ALL']+SOURCES:
        cells=[]
        for p in PCTS:
            z=E2[(E2.model==m)&(E2.training_percent==p)]
            if s!='ALL':z=z[z.source==s]
            n=len(z)
            counts=[int((z.test_nMAE<=t).sum()) for t in [.15,.20,.25]]
            counts.append(int(((z.test_nMAE<=.20)&(z.test_R2>=.75)).sum()))
            cells.append('/'.join(map(str,counts)))
        rows.append(['All tasks' if s=='ALL' else source(s),str(n),*cells])
    table(d,['Source category','N','10% labels','30% labels','50% labels','70% labels','100% labels'],rows,[1.6,.3,1.06,1.06,1.06,1.06,1.06],10)
    if im%2==1:
        note(d,'For an individual source, one task corresponds to one monitoring site. All-task counts pool the 86 site–source tasks without site reweighting. Criteria use unrounded task metrics averaged over repetitions. '+common)
records['S5_threshold_rows']=180

# S5 B All 35 failed tasks
fail=E2[(E2.model=='tabpfn')&(E2.training_percent==30)&(E2.test_nMAE>.20)].sort_values(['source','site'])
assert len(fail)==35
meta=REPEAT[(REPEAT.model=='tabpfn')&(REPEAT.training_percent==30)].groupby(['site','source']).agg(n_train=('n_train_used','first'),n_test=('n_test','first'),n_repeats=('sampling_seed','nunique'))
for i in range(2):
    page(d,'Table S5 continued');text(d,f'B{i+1}  TabPFN tasks failing the main threshold at 30 percent labels',11,True)
    rows=[]
    for r in fail.iloc[i*18:(i+1)*18].itertuples():
        a=meta.loc[(r.site,r.source)]
        rows.append([r.site,source(r.source),str(a.n_train),str(a.n_test),f(r.test_nMAE),f(r.test_R2),f(r.test_MAE,2)])
    table(d,['Site','Source category','Train\nn','Test\nn','nMAE','R²','MAE_raw'],rows,[1.05,1.78,.50,.50,.67,.67,2.03],10)
    note(d,'All 35 tasks with nMAE >0.20 at 30% retained labels are listed across parts B1 and B2. Train n is the number of retained historical labels per sampling selection. Each metric is averaged over the 10 selections; model seed is fixed at 42. No task is removed from the other summaries. '+unitnote)
records['S5_failed_tasks']=len(fail)

# S5 C Dates and source-independent sampling coverage, all fractions
rr=REPEAT[REPEAT.model.eq('tabpfn')].copy()
# Assert archived IDs and dates are identical across source tasks at a given site and repeat.
checks=rr.groupby(['site','training_percent','sampling_seed'],dropna=False).selected_train_sample_ids.nunique()
assert checks.max()==1
rr=rr.drop_duplicates(['site','training_percent','sampling_seed'])
season_order=['DJF','MAM','JJA','SON']
def parts(x):return set(str(x).split('|'))
def seas(x):return ' '.join(s for s in season_order if s in parts(x))
ss=[]
for (site,p),g in rr.groupby(['site','training_percent']):
    overlap=[len(parts(a)&parts(b)) for a,b in zip(g.selected_seasons,g.test_seasons)]
    ss.append({'site':site,'training_percent':int(p),'n':int(g.n_train_used.iloc[0]),'repeats':len(g),
               'month_mean':g.selected_month_count_of_12.mean(),'month_min':int(g.selected_month_count_of_12.min()),'month_max':int(g.selected_month_count_of_12.max()),
               'season_mean':g.selected_season_count_of_4.mean(),'season_min':int(g.selected_season_count_of_4.min()),'season_max':int(g.selected_season_count_of_4.max()),
               'test_overlap_mean':np.mean(overlap),'test_overlap_min':min(overlap),'test_overlap_max':max(overlap)})
coverage=pd.DataFrame(ss);coverage.to_csv(QA/'season_coverage_all_fractions.csv',index=False)
sites=sorted(rr.site.unique())
page(d,'Table S5 continued');text(d,'C1  Historical and test period coverage at the 16 monitoring sites',11,True)
rows=[]
for site in sites:
    g=rr[rr.site.eq(site)].iloc[0]
    absent=parts(g.test_seasons)-parts(g.full_history_seasons)
    rows.append([site,g.history_train_start+'\nto '+g.history_train_end,g.test_start+'\nto '+g.test_end,
                 seas(g.full_history_seasons),seas(g.test_seasons),' '.join(s for s in season_order if s in absent) or 'None'])
table(d,['Site','Full historical\ntraining period','Fixed later\ntest period','History\nseasons','Test\nseasons','Test seasons\nabsent in history'],rows,[1.05,1.40,1.40,1.1,1.1,1.15],9.5)
note(d,'DJF = December–February; MAM = March–May; JJA = June–August; SON = September–November. Month coverage counts distinct calendar months of the year (out of 12), not the number of sampled month–year combinations. Seasons are assigned from the observation month.')
coim=rr[rr.site.isin(['COIM_TR','COIM_UB'])&(rr.training_percent==100)][['site','full_history_seasons','test_seasons','history_train_start','history_train_end','test_start','test_end']].to_dict('records')
audit['Coimbra_coverage']=coim
for k in range(4):
    page(d,'Table S5 continued');text(d,f'C{k+2}  Coverage of retained historical labels',11,True)
    rows=[]
    for site in sites[k*4:(k+1)*4]:
        for p in PCTS:
            r=coverage[(coverage.site==site)&(coverage.training_percent==p)].iloc[0]
            rows.append([site if p==10 else '',f'{p}%',str(r.n),str(r.repeats),f"{f(r.month_mean,1)} [{r.month_min}–{r.month_max}]",f"{f(r.season_mean,1)} [{r.season_min}–{r.season_max}]",f"{f(r.test_overlap_mean,1)} [{r.test_overlap_min}–{r.test_overlap_max}]"])
    table(d,['Site','Labels','Train\nn','Selections','Calendar months\nmean [min–max]','Seasons\nmean [min–max]','Test seasons also\nin selected history'],rows,[1.05,.48,.53,.68,1.50,1.35,1.61],10)
    note(d,'Counts are calculated directly from archived sample IDs and dates. At 10–70%, means and ranges describe 10 historical sampling selections. At 100%, the entire historical pool is used once; the 10 model seeds do not create 10 different date selections. The last column counts test seasons represented in each retained historical selection; its maximum is the number of seasons present in that site’s test set. Source tasks at each site share the same retained observation IDs.')
    note(d,'At COIM_TR and COIM_UB, JJA is absent from the complete historical training pool. This limitation persists even at 100% labels; it must not be interpreted as an effect created by random label reduction.')
records['S5_period_audit_rows']=16;records['S5_season_rows']=len(coverage)

# S5 D Per-site results for the two small source subsets
loso=pd.read_csv(OUT/'02_site_variation/LOSO_aggregation_each_omitted_site.csv')
loso=loso[loso.phase.eq('budget')]
lr=pd.read_csv(OUT/'02_site_variation/LOSO_aggregation_min_max.csv')
lr=lr[lr.phase.eq('budget')]
for ns,s in enumerate(['Industrial','Sea-salt']):
    z=E2[E2.source.eq(s)]
    assert z.site.nunique()==(4 if s=='Industrial' else 6)
    page(d,'Table S5 continued');text(d,f'D{ns+1}  {source(s)} by monitoring site and label fraction',11,True)
    rows=[]
    for site in sorted(z.site.unique()):
        for p in PCTS:
            vv=z[(z.site==site)&(z.training_percent==p)].set_index('model')
            count=rr[(rr.site==site)&(rr.training_percent==p)].n_train_used.iloc[0]
            rows.append([site if p==10 else '',f'{p}%',str(int(count)),*[f(vv.loc[m,'test_nMAE']) for m in MODELS]])
    table(d,['Site','Labels','Train n','TabPFN-3','XGBoost','CatBoost','RF'],rows,[1.1,.6,.7,1.2,1.2,1.2,1.2],10)
    note(d,'Cells give nMAE for the indicated site–source task, averaged over repetitions. Full history (100%) uses 10 model seeds; 10–70% uses 10 historical sampling selections with model seed 42. All five tested fractions are shown.')
    page(d,'Table S5 continued');text(d,f'E{ns+1}  {source(s)} sensitivity to omission of one site',11,True)
    rows=[]
    for site in sorted(z.site.unique()):
        for p in PCTS:
            vv=loso[(loso.source==s)&(loso.omitted_site==site)&(loso.training_percent==p)].set_index('model')
            rows.append([site if p==10 else '',f'{p}%',*[f(vv.loc[m,'nMAE_mean']) for m in MODELS]])
    table(d,['Omitted site','Labels','TabPFN-3','XGBoost','CatBoost','RF'],rows,[1.1,.6,1.375,1.375,1.375,1.375],10)
    text(d,'Range of means across all possible single site omissions',10,True)
    rows=[]
    for p in PCTS:
        vv=lr[(lr.source==s)&(lr.training_percent==p)].set_index('model')
        rows.append([f'{p}%',*[iv(vv.loc[m,'LOSO_nMAE_mean_min'],vv.loc[m,'LOSO_nMAE_mean_max']) for m in MODELS]])
    table(d,['Labels','TabPFN-3','XGBoost','CatBoost','RF'],rows,[.6,1.65,1.65,1.65,1.65],10)
    note(d,'Leave-one-site-out (LOSO) is applied only to aggregation: each row omits one monitoring site and averages the remaining site values (3 industrial sites or 5 sea-salt sites). Models are not retrained, and this analysis is not validation at an unseen site. The final table reports the minimum and maximum of these remaining-site means.')
records['S5_small_source_task_values']=200;records['S5_LOSO_omission_values']=200;records['S5_LOSO_range_values']=40
path5=DEST/'Table_S5_Thresholds_Seasonal_Coverage_and_Site_Sensitivity.docx';d.save(path5)
audit['files']['S5']={'path':str(path5),'tables':len(d.tables),'planned_pages':13}
audit['coverage_records']=records
audit['endpoint_differences']=shifts
audit['consistency_checks']={'35_failed_tasks':len(fail)==35,'80_site_fraction_season_rows':len(coverage)==80,'sampling_ids_identical_across_sources':bool(checks.max()==1)}
(QA/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(audit,indent=2,ensure_ascii=False))
