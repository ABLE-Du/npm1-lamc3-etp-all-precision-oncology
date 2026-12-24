# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""P308: actual donor-state static projection; no placeholder/scientific simulations.
Run only after real INPUT_CONTRACT.json and P307 completion are handed over.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('NUMEXPR_NUM_THREADS','1')
import argparse,json,hashlib,datetime,sys,platform,itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

O=Path(__file__).resolve().parent;R=O.parents[1]
P2=R/'phase2_driver_20261117/tables';OLD=R/'phase4_virtual_lineage/06_recovery_v6_20261123'
SOURCE={}
EXPECTED_STATES=['ETP','DN(early)','DN(P)','DN(Q)','DP(P)','DP(Q)','\u03b1\u03b2T(entry)']
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def source(p):
 p=Path(p);assert p.exists(),f'Actual input missing: {p}';SOURCE[str(p)]={'sha256':sha(p),'bytes':p.stat().st_size};return p
def dump(name,x):
 (O/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def table(name,x):
 if not isinstance(x,pd.DataFrame):x=pd.DataFrame(x)
 x.to_csv(O/name,sep='\t',index=False,na_rep='NA');return x
def read(p,index=False):return pd.read_csv(source(p),sep='\t',index_col=0 if index else None,encoding='utf-8-sig')
def resolve(p):
 q=Path(p);return q if q.is_absolute() else R/q
def checkmatrix(x,integer=False):
 assert x.index.is_unique and x.columns.is_unique
 a=x.to_numpy(float);assert np.isfinite(a).all() and (a>=0).all()
 if integer:assert np.equal(a,np.rint(a)).all(),'Not raw integer counts'
 assert (a.sum(0)>0).all(),'Empty library; do not silently fill'
def rank(x):return x.rank(axis=0,method='average').sub(1).div(len(x)-1)
def medrange(v):
 a=np.array(v,float);a=a[np.isfinite(a)]
 return dict(median=float(np.median(a)),minimum=float(a.min()),maximum=float(a.max())) if len(a) else dict(median=None,minimum=None,maximum=None)

def load_inputs(contract):
 cfg=json.loads(source(contract).read_text(encoding='utf-8-sig'))
 assert cfg.get('upstream_complete') is True,'P307 actual completion required'
 assert cfg.get('counts_are_raw') is True and cfg.get('full_measured_feature_universe') is True
 for p in cfg['acceptance_sources']:source(resolve(p))
 assert cfg.get('expected_input_sha256'),'Actual P307 handoff hashes required'
 for p,h in cfg['expected_input_sha256'].items():assert sha(source(resolve(p)))==h,f'P307 handoff hash mismatch: {p}'
 pb=read(resolve(cfg['counts']),True);meta=read(resolve(cfg['metadata']));gm=read(resolve(cfg['gene_mapping']))
 rename=cfg.get('metadata_column_map',{})
 meta=meta.rename(columns=rename)
 required=['pseudobulk_id','donor_id','state','age_class','n_cells']
 assert set(required)<=set(meta),f'Metadata lacks {set(required)-set(meta)}'
 assert set(meta.state)==set(EXPECTED_STATES),'Exact seven-state source annotation whitelist, including Greek alpha beta entry, required'
 assert meta.pseudobulk_id.is_unique and set(meta.pseudobulk_id)==set(pb.columns)
 assert not meta[['donor_id','state','age_class']].isna().any().any()
 meta['age_class']=meta.age_class.str.lower();assert set(meta.age_class)<={'child','adult','fetal','unknown'}
 assert not meta.duplicated(['donor_id','state','age_class']).any(),'Duplicate donor-state units: aggregate upstream with traceability'
 assert meta.groupby('donor_id').age_class.nunique().max()==1
 if 'tissue' in meta:
  assert meta.tissue.str.lower().isin(cfg.get('allowed_thymus_tissue_labels',['thymus'])).all(),'Non-thymus PB must not enter'
 else:assert cfg.get('all_thymus_certified') is True
 assert (meta.n_cells>0).all();checkmatrix(pb,True)
 if 'total_counts' in meta:
  assert np.allclose(pb.sum(0).loc[meta.pseudobulk_id],meta.total_counts,rtol=0,atol=0)
 # Full ENSG stable IDs supplied by source. Symbols remain provenance, not aggregation keys.
 stable=pb.index.astype(str).str.replace(r'\.\d+$','',regex=True)
 assert stable.str.fullmatch(r'ENSG\d+').all(),'Explicit upstream mapping needed for non-Ensembl feature IDs'
 assert stable.is_unique,'Ambiguous stable IDs: do not sum distinct features implicitly'
 pb.index=stable;pb.index.name='gene_id'
 assert {'gene_id','stable_gene_id','measured_in_source'}<=set(gm)
 assert gm.gene_id.is_unique and gm.stable_gene_id.is_unique
 assert set(pb.index)==set(gm.stable_gene_id.astype(str)),'Full measured feature universe mismatch'
 assert gm.measured_in_source.astype(str).str.lower().isin(['true','1']).all()
 meta['age_group']=np.where(meta.age_class.isin(['child','adult']),'postnatal',meta.age_class)
 meta['primary_eligible']=meta.n_cells>=20;meta['min50_eligible']=meta.n_cells>=50
 meta=meta.set_index('pseudobulk_id').loc[pb.columns].rename_axis('pseudobulk_id').reset_index()
 assert meta.columns.is_unique and meta.pseudobulk_id.is_unique
 dump('STATE_CODEPOINT_AUDIT.json',{'actual_states':[{ 'state':s,'unicode_codepoints':[f'U+{ord(c):04X}' for c in s]} for s in sorted(meta.state.unique())],'expected_exact_states':EXPECTED_STATES,'exact_match':True})
 return cfg,pb,meta,gm

def program_sets(universe,defs,members,annotation):
 membership=members.groupby('gene_id').program.nunique();direct=set(annotation.loc[annotation.symbols.isin(['NPM1','LAMC3']),'gene_id'])
 sets={};rows=[];mapping=[]
 for name in defs.program:
  raw=set(members.loc[members.program==name,'gene_id']);measured=raw&set(universe)
  versions={'frozen_full':measured,'exclusive_members':{g for g in measured if membership.get(g,0)==1},'exclude_NPM1_LAMC3':measured-direct}
  for v,ids in versions.items():
   sets[v,name]=sorted(ids);rows.append(dict(program=name,version=v,frozen_members=len(raw),common_measured_members=len(measured),used_members=len(ids),measured_fraction=len(measured)/len(raw),score_evaluable=len(ids)>=3,universe_genes=len(universe)))
  for g in sorted(raw):mapping.append(dict(program=name,gene_id=g,measured_common=g in measured,exclusive=membership.get(g,0)==1,direct_parent_gene=g in direct))
 return sets,rows,mapping

def scores_for(values,meta,sets,quantification,cohort):
 assert meta.columns.is_unique and meta.sample_id.is_unique
 assert set(meta.sample_id)==set(values.columns),'Analysis sample key mismatch'
 ranks=rank(values);rows=[];lookup=meta.set_index('sample_id').to_dict('index')
 for (version,program),ids in sets.items():
  if len(ids)<3:means=pd.Series(np.nan,index=values.columns)
  else:means=ranks.loc[ids].mean(0)
  positive=(values.loc[ids]>0).sum(0) if ids else pd.Series(0,index=values.columns)
  for sample in values:
   rows.append(dict(sample_id=sample,program=program,version=version,quantification=quantification,score=float(means[sample]),used_genes=len(ids),positive_members=int(positive[sample]),system='thymus',patient_n=1,cohort=cohort,**lookup[sample]))
 return rows,ranks

def normal_summaries(scores,min_cells=20,variant='frozen_full',label='primary'):
 x=scores[(scores.version==variant)&(scores.n_cells>=min_cells)].copy();rows=[]
 for age in ['postnatal','child','adult','fetal','unknown']:
  sub=x[x.age_group==age] if age in ['postnatal','fetal','unknown'] else x[x.age_class==age]
  for state,program in itertools.product(sorted(scores.state.unique()),sorted(scores.program.unique())):
   d=sub[(sub.state==state)&(sub.program==program)]
   assert d.donor_id.is_unique
   r=dict(age_panel=age,state=state,program=program,version=variant,analysis=label,n_donors=d.donor_id.nunique(),n_cells_total=int(d.n_cells.sum()),donor_ids=';'.join(sorted(d.donor_id)),status='COMPUTED' if len(d) else 'NO_ELIGIBLE_DONOR_STATE',**medrange(d.score))
   rows.append(r)
 return pd.DataFrame(rows)

def compare_case(normal,bulk,programs,label='primary',min_cells=20,version='frozen_full',quant='bulk_TPM_rank'):
 n=normal[(normal.version==version)&(normal.n_cells>=min_cells)];b=bulk[(bulk.version==version)&(bulk.quantification==quant)]
 caseid=b.loc[b.group=='case_bulk','sample_id'].unique();assert len(caseid)==1
 case=b[b.sample_id==caseid[0]].set_index('program').score.reindex(programs)
 if label=='primary':assert case.notna().all(),'Primary case program coverage inadequate'
 rows=[];distance=[];lodo=[];donor_dist=[]
 for age in ['postnatal','child','adult','fetal','unknown']:
  sub=n[n.age_group==age] if age in ['postnatal','fetal','unknown'] else n[n.age_class==age]
  fixed_states=[]
  for state in sorted(normal.state.unique()):
   d=sub[sub.state==state]
   mat=d.pivot(index='donor_id',columns='program',values='score').reindex(columns=programs)
   if mat.notna().all(axis=None) and len(mat)>=3:fixed_states.append(state)
   for program in programs:
    v=mat[program].dropna();c=float(case[program]);rows.append(dict(system='thymus',age_panel=age,state=state,program=program,analysis=label,version=version,quantification=quant,patient_n=1,score=c,case_score=c,n_donors=len(v),donor_median=float(v.median()) if len(v) else np.nan,donor_min=float(v.min()) if len(v) else np.nan,donor_max=float(v.max()) if len(v) else np.nan,case_minus_donor_median=c-float(v.median()) if len(v) else np.nan,case_empirical_percentile=float(((v<c).sum()+.5*(v==c).sum())/len(v)) if len(v) and np.isfinite(c) else np.nan,state_ranking_eligible=state in fixed_states,status='NO_ELIGIBLE_DONOR_OR_PROGRAM' if not len(v) else 'DESCRIPTIVE_FEWER_THAN3_DONORS' if len(v)<3 else 'COMPUTED'))
   for donor,row in mat.iterrows():
    donor_dist.append(dict(age_panel=age,state=state,donor_id=donor,analysis=label,version=version,quantification=quant,mean_absolute_program_distance=float((row-case).abs().mean()) if row.notna().all() else np.nan,programs=len(programs)))
   if state in fixed_states and case.notna().all():distance.append(dict(age_panel=age,state=state,analysis=label,version=version,quantification=quant,n_donors=len(mat),distance=float((mat.median()-case).abs().mean()),metric='mean_absolute_difference_of_8_fixed_program_scores'))
  if not fixed_states or not case.notna().all():continue
  for omitted in sorted(sub.donor_id.unique()):
   for state in fixed_states:
    d=sub[(sub.state==state)&(sub.donor_id!=omitted)];mat=d.pivot(index='donor_id',columns='program',values='score').reindex(columns=programs)
    if len(mat)<2 or not mat.notna().all(axis=None):continue
    lodo.append(dict(age_panel=age,state=state,omitted_donor=omitted,analysis=label,version=version,quantification=quant,remaining_donors=len(mat),donor_present_in_original_state=omitted in set(sub[sub.state==state].donor_id),distance=float((mat.median()-case).abs().mean())))
 dis=pd.DataFrame(distance);lo=pd.DataFrame(lodo)
 if len(dis):dis['descriptive_state_rank']=dis.groupby('age_panel').distance.rank(method='min')
 if len(lo):lo['descriptive_state_rank']=lo.groupby(['age_panel','omitted_donor']).distance.rank(method='min')
 return pd.DataFrame(rows),dis,lo,pd.DataFrame(donor_dist)

def gene_loo(ranks,sets,meta,cohort):
 rows=[]
 for program in sorted({p for v,p in sets}):
  ids=sets['frozen_full',program]
  if len(ids)<4:continue
  a=ranks.loc[ids].to_numpy();base=a.mean(0);loo=(a.sum(0)[None,:]-a)/(len(ids)-1)
  for j,sample in enumerate(ranks):
   changes=loo[:,j]-base[j];k=int(np.argmax(np.abs(changes)))
   rows.append(dict(cohort=cohort,sample_id=sample,program=program,full_score=float(base[j]),n_genes=len(ids),LOO_score_min=float(loo[:,j].min()),LOO_score_max=float(loo[:,j].max()),maximum_abs_change=float(abs(changes[k])),max_influence_gene=ids[k]))
 return rows

def composition(pb,meta,universe,sets):
 rows=[]
 # Only observed, eligible states; raw sum retains library/cell yield effects.
 for donor,md in meta[meta.n_cells>=20].groupby('donor_id'):
  cols=md.pseudobulk_id.tolist()
  if len(cols)<2:continue
  full=pb[cols];aggregate=full.sum(1);cpm=full.div(full.sum(0),axis=1)*1e6;equal=cpm.mean(1)
  values=pd.DataFrame({'observed_state_raw_sum':aggregate.loc[universe],'equal_state_full_library_CPM_mean':equal.loc[universe]});ranked=rank(values)
  for program in sorted({p for v,p in sets}):
   ids=sets['frozen_full',program]
   for version in values:
    rows.append(dict(donor_id=donor,age_class=md.age_class.iloc[0],age_group=md.age_group.iloc[0],n_states=len(md),states=';'.join(sorted(md.state)),n_cells=int(md.n_cells.sum()),program=program,version=version,score=float(ranked.loc[ids,version].mean()) if len(ids)>=3 else np.nan,patient_n=1,interpretation='reference sampling-composition sensitivity only; not patient deconvolution'))
 return rows

def run(contract):
 print('P308_BEGIN_REAL_INPUT_ACCEPTANCE',now(),flush=True)
 source(__file__)
 frozen=json.loads(source(O/'FROZEN_METHOD.json').read_text(encoding='utf-8-sig'));assert all(sha(Path(p))==h for p,h in frozen['sources'].items())
 addon=json.loads(source(O/'METHOD_ADDENDUM_FREEZE.json').read_text(encoding='utf-8-sig'));assert all(sha(Path(p))==h for p,h in addon['sources'].items())
 cfg,pb,meta,gm=load_inputs(contract)
 print('P308_ACCEPTED_REAL_REFERENCE',json.dumps({'features':len(pb),'pseudobulks':len(meta),'donors':int(meta.donor_id.nunique())}),flush=True)
 rna=read(P2/'GSE243914_case_reference_TPM.tsv',True);cr=read(R/'expression/gene_counts_raw_estimated.tsv',True);pr=read(P2/'GSE243914_Salmon_gene_estimated_counts.tsv',True);counts=pd.concat([cr,pr],axis=1)
 clinical=read(P2/'GSE243914_patient_identity_audit.tsv');ann=read(R/'expression/gene_reference_availability.tsv').fillna('');defs=read(P2/'external_program_definitions.tsv');members=read(P2/'external_program_gene_members.tsv')
 assert len(defs)==8 and defs.program.is_unique;assert len(rna.columns)==25 and set(rna.columns)==set(counts.columns)
 checkmatrix(rna);checkmatrix(counts)
 measured=ann.loc[ann.gene_measurable_in_primary.astype(str).str.lower()=='true','gene_id']
 universe=sorted(set(pb.index)&set(rna.index)&set(counts.index)&set(measured));assert len(universe)>1000
 print('P308_FIXED_MEASURED_UNIVERSE',len(universe),flush=True)
 coverage=[];measuredset=set(measured);universeset=set(universe)
 for g in sorted(set(pb.index)|set(rna.index)):
  coverage.append(dict(gene_id=g,in_thymus_measured=g in pb.index,in_bulk_TPM=g in rna.index,in_bulk_count=g in counts.index,in_primary_annotation_measurable=g in measuredset,retained_common=g in universeset))
 table('common_gene_universe.tsv',coverage)
 sets,cv,mp=program_sets(universe,defs,members,ann);table('program_coverage.tsv',cv);table('program_gene_mapping.tsv',mp)
 table('normal_sample_eligibility.tsv',meta)
 case=[c for c in rna if c.startswith('SCH_ETP_01')];assert len(case)==1
 bm=[dict(sample_id=case[0],group='case_bulk',donor_id='one_case',state='case')]
 for r in clinical.itertuples():bm.append(dict(sample_id=r.GSM,group=r.disease,donor_id=str(r.author_patient_id),state=r.disease))
 bulkmeta=pd.DataFrame(bm);assert set(bulkmeta.sample_id)==set(rna.columns)
 assert (bulkmeta.group=='ETP-ALL').sum()==6 and (bulkmeta.group=='T-ALL').sum()==18
 table('disease_metadata_readonly_copy.tsv',clinical)
 nm=meta.rename(columns={'sample_id':'source_sample_ids','pseudobulk_id':'sample_id'}).copy();assert nm.columns.is_unique and nm.sample_id.is_unique;nm['group']='normal_thymus';nr,nrank=scores_for(pb.loc[universe],nm,sets,'raw_UMI_rank','normal_thymus')
 br,rrank=scores_for(rna.loc[universe],bulkmeta,sets,'bulk_TPM_rank','disease_bulk');bc,crank=scores_for(counts.loc[universe],bulkmeta,sets,'bulk_Salmon_estimated_counts_rank','disease_bulk')
 normal=table('normal_program_scores.tsv',nr);bulk=table('bulk_program_scores.tsv',br+bc)
 nrank.to_csv(O/'thymus_common_ranks.tsv.gz',sep='\t',compression='gzip');rrank.to_csv(O/'bulk_TPM_common_ranks.tsv.gz',sep='\t',compression='gzip');crank.to_csv(O/'bulk_counts_common_ranks.tsv.gz',sep='\t',compression='gzip')
 summary=[];compare=[];dists=[];lodos=[];donord=[]
 analyses=[('primary',20,'frozen_full','bulk_TPM_rank'),('min50_cells',50,'frozen_full','bulk_TPM_rank'),('exclusive_members',20,'exclusive_members','bulk_TPM_rank'),('exclude_NPM1_LAMC3',20,'exclude_NPM1_LAMC3','bulk_TPM_rank'),('estimated_fragment_ranks',20,'frozen_full','bulk_Salmon_estimated_counts_rank')]
 for label,minimum,version,quant in analyses:
  print('P308_COMPUTE_SENSITIVITY',label,flush=True)
  summary.append(normal_summaries(normal,minimum,version,label))
  a,b,c,d=compare_case(normal,bulk,defs.program.tolist(),label,minimum,version,quant);compare.append(a);dists.append(b);lodos.append(c);donord.append(d)
 table('donor_state_program_summary.tsv',pd.concat(summary,ignore_index=True));comparisons=table('case_state_projection.tsv',pd.concat(compare,ignore_index=True));distances=table('state_program_distance.tsv',pd.concat(dists,ignore_index=True));lo=table('leave_one_donor_out.tsv',pd.concat(lodos,ignore_index=True));table('donor_state_distances.tsv',pd.concat(donord,ignore_index=True))
 table('state_eligibility_summary.tsv',comparisons[comparisons.analysis.isin(['primary','min50_cells'])][['analysis','age_panel','state','n_donors','state_ranking_eligible','status']].drop_duplicates())
 table('leave_one_gene_out.tsv',gene_loo(nrank,sets,nm,'normal_thymus')+gene_loo(rrank,sets,bulkmeta,'disease_bulk_TPM'))
 table('composition_sensitivity.tsv',composition(pb,meta,universe,sets))
 disease=[]
 for (v,q,p),d in bulk.groupby(['version','quantification','program']):
  c=float(d.loc[d.group=='case_bulk','score'].iloc[0])
  for group in ['ETP-ALL','T-ALL']:
   x=d[d.group==group];assert x.donor_id.is_unique
   disease.append(dict(cohort=group,program=p,version=v,quantification=q,case_score=c,reference_n=len(x),patient_n=1,reference_median=x.score.median(),reference_min=x.score.min(),reference_max=x.score.max(),case_desc_rank=1+int((x.score>c).sum()),interpretation='same-pipeline disease background; not healthy thymus ancestry'))
 table('disease_background_comparison.tsv',disease)
 # Existing bone marrow result is imported unchanged as a separate system.
 oldacc=json.loads(source(OLD/'projection/acceptance.json').read_text(encoding='utf-8-sig'));assert oldacc['complete'] and oldacc['common_universe_genes']==19312
 bmscores=read(OLD/'projection/program_scores.tsv');bmscores['system']='bone_marrow';bmscores['patient_n']=1;bmscores['universe_genes']=19312;bmscores['source_branch']='06_recovery_v6_20261123 unchanged';table('bone_marrow_separate_reused_scores.tsv',bmscores)
 qc_status={};qc_compare=[];qc_distance=[];qc_lodo=[]
 for key,label in [('matched','matched_samples_only'),('strict_mt10','strict_mt10')]:
  print('P308_COMPUTE_UPSTREAM_QC',label,flush=True)
  assert cfg.get(key+'_counts') and cfg.get(key+'_metadata'),f'Pre-specified actual sensitivity input required: {key}'
  other=read(resolve(cfg[key+'_counts']),True);om=read(resolve(cfg[key+'_metadata'])).rename(columns=cfg.get('metadata_column_map',{}));other.index=other.index.astype(str).str.replace(r'\.\d+$','',regex=True);checkmatrix(other,True)
  assert set(pb.index)==set(other.index) and set(other.columns)==set(om.pseudobulk_id)
  om['age_class']=om.age_class.str.lower();om['age_group']=np.where(om.age_class.isin(['child','adult']),'postnatal',om.age_class);om['group']='normal_thymus'
  assert om.pseudobulk_id.is_unique and not om.duplicated(['donor_id','state','age_class']).any()
  assert set(om.age_class)<={'child','adult','fetal','unknown'} and (om.n_cells>0).all()
  assert om.groupby('donor_id').age_class.nunique().max()==1
  assert om.tissue.str.lower().isin(cfg.get('allowed_thymus_tissue_labels',['thymus'])).all()
  osm=om.rename(columns={'sample_id':'source_sample_ids','pseudobulk_id':'sample_id'});assert osm.columns.is_unique and osm.sample_id.is_unique
  sr,_=scores_for(other.loc[universe],osm,sets,'raw_UMI_rank','normal_thymus_'+label);sensitive=table(label+'_scores.tsv',sr)
  a,b,c,d=compare_case(sensitive,bulk,defs.program.tolist(),label);table(label+'_comparison.tsv',a);table(label+'_distance.tsv',b);table(label+'_LODO.tsv',c)
  table(label+'_sample_eligibility.tsv',om);qc_status[label]='COMPUTED';qc_compare.append(a);qc_distance.append(b);qc_lodo.append(c)
 # Changes are described, never selected as a new primary result.
 ss=pd.concat([comparisons]+qc_compare,ignore_index=True).rename(columns={'analysis':'version_analysis'});ss['score']=ss.case_minus_donor_median;ss['score_definition']='case_score_minus_normal_donor_median';ss['comparison']=ss.age_panel+':'+ss.state;table('projection_sensitivity.tsv',ss)
 all_distances=pd.concat([distances]+qc_distance,ignore_index=True);table('all_prespecified_state_distances.tsv',all_distances)
 table('all_prespecified_LODO.tsv',pd.concat([lo]+qc_lodo,ignore_index=True))
 make_figures(normal,bulk,distances,lo,defs.program.tolist())
 print('P308_FIGURES_WRITTEN_VERIFYING_SOURCE_HASHES',flush=True)
 report(meta,cv,comparisons,all_distances,lo,disease,len(universe),qc_status)
 unchanged={p:sha(p)==v['sha256'] for p,v in SOURCE.items()};assert all(unchanged.values())
 dump('INPUT_HASHES.json',SOURCE);dump('ACCEPTANCE.json',dict(utc=now(),status='COMPLETED_STATIC_THYMUS_PROJECTION_NOT_DYNAMIC_OR_CAUSAL',patient_n=1,programs=8,common_measured_genes=len(universe),normal_donors=int(meta.donor_id.nunique()),primary_eligible_donors_by_age={k:int(v) for k,v in meta[meta.n_cells>=20].groupby('age_class').donor_id.nunique().to_dict().items()},normal_PB=len(meta),no_missing_gene_zero_fill=True,universe_fixed_in_all_thymus_analyses=True,program_definitions_unchanged=True,LODO_computed=len(lo)>0,upstream_QC_sensitivity=qc_status,source_unchanged=unchanged,BM_reused_separate_universe=19312,RegVelo='not_admissible_no_validated_us',CellOracle='not_admissible_no_qualified_GRN',fusion_counterfactual='not_identifiable'))
 dump('RUNTIME.json',dict(utc=now(),executable=sys.executable,version=sys.version,platform=platform.platform(),argv=sys.argv))
 (O/'CURRENT_STEP.md').write_text('# P308 [deidentified_zh_text]\n\n[deidentified_zh_text]×[deidentified_zh_text]、[deidentified_zh_text]bulk[deidentified_zh_text]，[deidentified_zh_text]ACCEPTANCE.json[deidentified_zh_text]P308_THYMUS_PROJECTION_CN.md。[deidentified_zh_text]；[deidentified_zh_text]CPU[deidentified_zh_text]。[deidentified_zh_text]、[deidentified_zh_text]BCL11B[deidentified_zh_text]。\n',encoding='utf-8')
 table('OUTPUT_MANIFEST.tsv',[dict(path=str(p.relative_to(O)),sha256=sha(p),bytes=p.stat().st_size) for p in sorted(O.iterdir()) if p.is_file() and p.name!='OUTPUT_MANIFEST.tsv'])
 print('P308_STATIC_PROJECTION_COMPLETE',json.dumps({'universe':len(universe),'PB':len(meta),'donors':int(meta.donor_id.nunique()),'LODO_rows':len(lo)}),flush=True)

def make_figures(normal,bulk,dist,lo,programs):
 x=normal[(normal.version=='frozen_full')&(normal.n_cells>=20)]
 case=bulk[(bulk.version=='frozen_full')&(bulk.quantification=='bulk_TPM_rank')&(bulk.group=='case_bulk')].set_index('program').score
 for age in ['postnatal','fetal']:
  sub=x[x.age_group==age];states=sorted(sub.state.unique());fig,axes=plt.subplots(2,4,figsize=(17,8),sharey=True)
  for ax,p in zip(axes.flat,programs):
   for k,s in enumerate(states):
    d=sub[(sub.state==s)&(sub.program==p)].sort_values('donor_id');colors=['#3182bd' if a=='child' else '#e6550d' if a=='adult' else '#756bb1' for a in d.age_class]
    ax.scatter(k+np.linspace(-.13,.13,len(d)),d.score,s=20,c=colors,alpha=.8)
    if len(d):ax.plot([k-.18,k+.18],[d.score.median()]*2,c='black',lw=1.)
   ax.axhline(case[p],color='#d73027',ls='--',lw=1.,label='case bulk');ax.set_xticks(range(len(states)),states,rotation=55,ha='right',fontsize=7);ax.set_title(p,fontsize=9);ax.set_ylim(0,1)
  fig.suptitle(f'{age}: each dot is one donor-state, red dashed = one case; platform-sensitive static scores')
  handles=[Line2D([0],[0],color='#d73027',ls='--',label='one case bulk'),Line2D([0],[0],color='black',label='normal donor median')]
  agecolors=[('child','#3182bd'),('adult','#e6550d')] if age=='postnatal' else [('fetal','#756bb1')]
  handles.extend(Line2D([0],[0],marker='o',linestyle='None',color=c,label=a+' donor') for a,c in agecolors)
  fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.95),ncol=len(handles),frameon=False)
  fig.tight_layout(rect=(0,0,1,.91))
  for ext in ['png','pdf','svg']:fig.savefig(O/f'program_distributions_{age}.{ext}',dpi=180)
  plt.close(fig)
 primary=dist[(dist.analysis=='primary')&dist.age_panel.isin(['postnatal','fetal'])]
 fig,axes=plt.subplots(1,2,figsize=(11,4.5))
 for ax,age in zip(axes,['postnatal','fetal']):
  d=primary[primary.age_panel==age].sort_values('distance');ax.barh(d.state,d.distance,color='#497b8b');ax.set_title(age+' (states with >=3 donors)');ax.set_xlabel('Mean absolute difference across 8 fixed programs')
 fig.suptitle('Descriptive expression compatibility only; not cell of origin or probability');fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(O/f'static_state_compatibility.{ext}',dpi=180)
 plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4.8))
 for ax,age in zip(axes,['postnatal','fetal']):
  sub=lo[(lo.analysis=='primary')&(lo.age_panel==age)];states=sorted(sub.state.unique())
  for k,state in enumerate(states):
   d=sub[sub.state==state];ax.scatter(k+np.linspace(-.16,.16,len(d)),d.distance,s=16,alpha=.6,color='#497b8b')
   ref=primary[(primary.age_panel==age)&(primary.state==state)]
   if len(ref):ax.scatter([k],[ref.distance.iloc[0]],marker='D',color='#d73027',s=35)
  ax.set_xticks(range(len(states)),states,rotation=45,ha='right');ax.set_title(age);ax.set_ylabel('8-program absolute distance')
 fig.suptitle('Leave one entire donor out (dots); full reference (red diamond); not patient confidence intervals');fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(O/f'leave_one_donor_out.{ext}',dpi=180)
 plt.close(fig)

def report(meta,coverage,comparisons,dist,lo,disease,G,qc_status):
 def md(df):
  return '\n'.join(['| '+' | '.join(df.columns)+' |','|'+'|'.join(['---']*len(df.columns))+'|']+['| '+' | '.join(str(x) for x in r)+' |' for r in df.itertuples(index=False,name=None)])
 selected=dist[(dist.analysis=='primary')&dist.age_panel.isin(['postnatal','child','adult','fetal'])].sort_values(['age_panel','distance'])
 counts=meta[meta.n_cells>=20].groupby('age_class').agg(donors=('donor_id','nunique'),pseudobulks=('pseudobulk_id','nunique'),cells=('n_cells','sum')).reset_index()
 allcov=pd.DataFrame(coverage);inadequate=allcov[~allcov.score_evaluable][['version','program','used_members','score_evaluable']]
 cov=allcov[allcov.version=='frozen_full'][['program','frozen_members','used_members','measured_fraction']]
 missing=comparisons[(comparisons.analysis.isin(['primary','min50_cells']))&(~comparisons.state_ranking_eligible)&comparisons.age_panel.isin(['postnatal','child','adult','fetal'])][['analysis','age_panel','state','n_donors','status']].drop_duplicates()
 sensitivity_best=dist[dist.age_panel.isin(['postnatal','fetal'])].sort_values('distance').groupby(['analysis','age_panel'],as_index=False).first()[['analysis','age_panel','state','distance','n_donors']]
 lsummary=lo[(lo.analysis=='primary')&lo.age_panel.isin(['postnatal','fetal'])].groupby(['age_panel','state']).agg(omitted_donors=('omitted_donor','nunique'),distance_min=('distance','min'),distance_max=('distance','max'),rank_min=('descriptive_state_rank','min'),rank_max=('descriptive_state_rank','max')).reset_index()
 dsummary=pd.DataFrame(disease);dsummary=dsummary[(dsummary.version=='frozen_full')&(dsummary.quantification=='bulk_TPM_rank')][['cohort','program','case_score','reference_n','reference_median','reference_min','reference_max','case_desc_rank']]
 text=f'''# P308 [deidentified_zh_text]：[deidentified_zh_text]

【[deidentified_zh_text]】[deidentified_zh_text]Park[deidentified_zh_text]×[deidentified_zh_text]pseudobulk[deidentified_zh_text]、24[deidentified_zh_text]bulk。[deidentified_zh_text]{G}，[deidentified_zh_text]patient_n=1；[deidentified_zh_text]n。[deidentified_zh_text]19,312[deidentified_zh_text]，[deidentified_zh_text]。

## [deidentified_zh_text]

{md(counts)}

[deidentified_zh_text]20[deidentified_zh_text]，[deidentified_zh_text]；[deidentified_zh_text]。[deidentified_zh_text]child/adult[deidentified_zh_text]，fetal[deidentified_zh_text]。[deidentified_zh_text]raw[deidentified_zh_text]metadata[deidentified_zh_text]，[deidentified_zh_text]。

[deidentified_zh_text]3[deidentified_zh_text]（[deidentified_zh_text]；0[deidentified_zh_text]NA，[deidentified_zh_text]）：

{md(missing)}

## [deidentified_zh_text]

{md(cov)}

[deidentified_zh_text]3[deidentified_zh_text]，[deidentified_zh_text]NA；[deidentified_zh_text]8[deidentified_zh_text]，[deidentified_zh_text]7[deidentified_zh_text]：

{md(inadequate)}

## [deidentified_zh_text]8[deidentified_zh_text]

{md(selected[['age_panel','state','n_donors','distance','descriptive_state_rank']].round(5))}

【[deidentified_zh_text]】[deidentified_zh_text]bulk[deidentified_zh_text]8[deidentified_zh_text]，[deidentified_zh_text]、[deidentified_zh_text]。[deidentified_zh_text]、[deidentified_zh_text]、[deidentified_zh_text]。[deidentified_zh_text]、[deidentified_zh_text]，[deidentified_zh_text]。

## [deidentified_zh_text]

[deidentified_zh_text]50[deidentified_zh_text]、[deidentified_zh_text]universe[deidentified_zh_text]bulk TPM[deidentified_zh_text]Salmon[deidentified_zh_text]、[deidentified_zh_text]、[deidentified_zh_text]NPM1/LAMC3[deidentified_zh_text]leave-one-out；[deidentified_zh_text]LODO[deidentified_zh_text]，[deidentified_zh_text]{len(lo)}[deidentified_zh_text]，[deidentified_zh_text]QC[deidentified_zh_text]。[deidentified_zh_text]state[deidentified_zh_text]CPM[deidentified_zh_text]，[deidentified_zh_text]。[deidentified_zh_text]Sample info[deidentified_zh_text]mt≤10%[deidentified_zh_text]QC[deidentified_zh_text]：{qc_status}。

[deidentified_zh_text]state[deidentified_zh_text]；[deidentified_zh_text]，[deidentified_zh_text]：

{md(sensitivity_best.round(5))}

[deidentified_zh_text]LODO[deidentified_zh_text]：

{md(lsummary.round(5))}

[deidentified_zh_text]universe[deidentified_zh_text]（[deidentified_zh_text]）：

{md(dsummary.round(5))}

[deidentified_zh_text]×[deidentified_zh_text]、[deidentified_zh_text]、[deidentified_zh_text]、LODO[deidentified_zh_text]。[deidentified_zh_text]；[deidentified_zh_text]3[deidentified_zh_text]。[deidentified_zh_text]，[deidentified_zh_text]。TPM[deidentified_zh_text]UMI[deidentified_zh_text]、[deidentified_zh_text]；[deidentified_zh_text]。ETP6[deidentified_zh_text]、[deidentified_zh_text]T-ALL18[deidentified_zh_text]，[deidentified_zh_text]。

## [deidentified_zh_text]

【[deidentified_zh_text]】[deidentified_zh_text]，[deidentified_zh_text]BCL11B[deidentified_zh_text]。[deidentified_zh_text]spliced/unspliced[deidentified_zh_text]，[deidentified_zh_text]RegVelo[deidentified_zh_text]；[deidentified_zh_text]GRN，[deidentified_zh_text]CellOracle[deidentified_zh_text]。[deidentified_zh_text]，P405[deidentified_zh_text]。[deidentified_zh_text]、[deidentified_zh_text]ZIP。

[deidentified_zh_text]/[deidentified_zh_text]SHA、[deidentified_zh_text]INPUT_HASHES.json、OUTPUT_MANIFEST.tsv、FROZEN_METHOD.json[deidentified_zh_text]P308[deidentified_zh_text]；[deidentified_zh_text]。[deidentified_zh_text]。
'''
 (O/'P308_THYMUS_PROJECTION_CN.md').write_text(text,encoding='utf-8')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input-contract',required=True);a=p.parse_args();run(Path(a.input_contract))
