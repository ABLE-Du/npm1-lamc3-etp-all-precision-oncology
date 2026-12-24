# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

import os
from pathlib import Path
import pandas as pd,numpy as np,json,gzip,re,hashlib
P=Path(os.environ.get('PHASE2_ROOT','./workspace/phase2_driver_20261117'));W=P.parent;T=P/'tables';I=P/'inputs';seed=20261117
def save(d,n):d.to_csv(T/n,sep='\t',index=False)
ann=pd.read_csv(I/'gene_annotation.tsv',sep='\t').fillna('');ann=ann.drop_duplicates('gene_id').set_index('gene_id');symbol=ann.symbol.to_dict();chrom=ann.chromosome.astype(str).to_dict()
orth=pd.read_csv(I/'ortholog_mapping.tsv',sep='\t');de=pd.read_csv(T/'mouse_DE_by_contrast.tsv',sep='\t');loo=pd.read_csv(T/'mouse_LOO_all_effects.tsv',sep='\t')
merged=de.merge(orth,on='mouse_gene_id',how='left',validate='many_to_one',indicator=True);save(merged,'mouse_DE_human_mapping_audit.tsv')
formal=merged[(merged.selected)&(merged._merge=='both')].copy();formal['direction']=np.where(formal.logFC>0,'up','down');formal['signature']=formal.contrast.str.replace('_vs_vector','',regex=False);save(formal,'mouse_formal_human_signatures.tsv')
loo=loo.merge(de[['mouse_gene_id','contrast','logFC','selected']],on=['mouse_gene_id','contrast'],suffixes=('','_full'));loo['direction_agreement']=(np.sign(loo.logFC)==np.sign(loo.logFC_full))&loo.logFC.notna()
stability=loo.groupby(['mouse_gene_id','contrast']).agg(LOO_runs=('analysis','size'),eligible_runs=('eligible','sum'),selected_runs=('selected','sum'),direction_agree_runs=('direction_agreement','sum'),min_logFC=('logFC','min'),max_logFC=('logFC','max')).reset_index();stability['selected_fraction_of9']=stability.selected_runs/9;save(stability,'mouse_signature_stability.tsv')
def lengths(path,out):
 dest=T/out
 if dest.exists() and os.environ.get('PHASE2_RECOMPUTE_LENGTHS')!='1':
  cached=pd.read_csv(dest,sep='\t');assert not cached.gene_id.duplicated().any() and (cached.union_exon_length>0).all();return cached.set_index('gene_id').union_exon_length
 intervals={};op=gzip.open if str(path).endswith('.gz') else open
 with op(path,'rt',encoding='utf-8') as f:
  for line in f:
   if line.startswith('#'):continue
   z=line.split('\t')
   if len(z)!=9 or z[2]!='exon':continue
   gid=re.sub(r'\.\d+(?=_PAR_Y|$)','',re.search(r'gene_id "([^"]+)"',z[8]).group(1));intervals.setdefault(gid,{}).setdefault((z[0],z[6]),[]).append((int(z[3]),int(z[4])))
 rows=[]
 for gid,regions in intervals.items():
  total=0
  for its in regions.values():
   lo=hi=None
   for a,b in sorted(its):
    if lo is None:lo,hi=a,b
    elif a<=hi+1:hi=max(hi,b)
    else:total+=hi-lo+1;lo,hi=a,b
   total+=hi-lo+1
  rows.append(dict(gene_id=gid,union_exon_length=total,reference=str(path),coordinate_groups=len(regions)))
 save(pd.DataFrame(rows),out);return pd.DataFrame(rows).set_index('gene_id').union_exon_length
len75=lengths(W/'fusion/references/Homo_sapiens.GRCh37.75.gtf','Ensembl75_union_exon_lengths.tsv');len38=lengths(P/'metadata/GENCODE38.annotation.gtf.gz','GENCODE38_union_exon_lengths.tsv')
case=pd.read_csv(I/'gene_counts_raw.tsv',sep='\t',index_col=0);ref=pd.read_csv(I/'GSE234608_counts_ensembl.tsv',sep='\t',index_col=0);meta=pd.read_csv(I/'GSE234608_reference_manifest.tsv',sep='\t').set_index('matrix_sample_id');patient=case.columns[0]
univ=case.index.intersection(ref.index);univ=univ[~univ.str.contains('_PAR_Y')];data=pd.concat([case.loc[univ],ref.loc[univ]],axis=1);etp=list(meta.index[meta.reference_group=='ETP-ALL'])
historical=pd.read_csv(I/'human_mapped_signatures.tsv',sep='\t');sets={}
for name in ['NPM1_MLF1','NPM1_CCDC28A']:
 sets['historical_'+name]={d:set(historical.loc[historical.signature_id==name+'_'+d,'human_gene_id']) for d in ['up','down']}
 sets['edgeR_'+name]={d:set(formal.loc[(formal.signature==name)&(formal.direction==d),'human_gene_id']) for d in ['up','down']}
program_ids={'HSC_differentiation_annotation':['GO:0060218'],'Hematopoietic_progenitor_differentiation':['GO:0002244'],'T_cell_differentiation':['GO:0030217'],'myeloid_differentiation':['GO:0030099'],'inflammatory_response':['GO:0006954'],'proliferation_cell_cycle':['R-HSA-1640170'],'PRC2_methylation':['R-HSA-212300'],'JAK_STAT':['GO:0007259']}
program_symbols={k:set() for k in program_ids};program_sources=[]
for fname in ['GO_Biological_Process_2025.gmt','Reactome_2022.gmt']:
 for line in (P/'metadata'/fname).read_text().splitlines():
  z=line.split('\t')
  for name,terms in program_ids.items():
   if any(term in z[0] for term in terms):program_symbols[name].update(z[2:]);program_sources.append(dict(program=name,term=z[0],library=fname,sha256=hashlib.sha256((P/'metadata'/fname).read_bytes()).hexdigest(),n_symbols=len(z[2:])))
assert all(program_symbols.values())
program_symbols['HOXA_gene_family']={v for v in symbol.values() if re.fullmatch(r'HOXA\d+',v)}
programs={k:set(ann.index[ann.symbol.isin(s)]) for k,s in program_symbols.items()}
save(pd.DataFrame(program_sources),'external_program_definitions.tsv');save(pd.DataFrame([dict(program=k,gene_id=g,symbol=symbol.get(g,'')) for k,ss in programs.items() for g in sorted(ss)]),'external_program_gene_members.tsv')
state_groups={'development':programs['HSC_differentiation_annotation']|programs['Hematopoietic_progenitor_differentiation']|programs['T_cell_differentiation'], 'inflammatory_myeloid':programs['inflammatory_response']|programs['myeloid_differentiation'], 'proliferation':programs['proliferation_cell_cycle']}
fusiongenes=set(ann.index[ann.symbol.isin(['NPM1','LAMC3'])]);autosomes={g for g in univ if chrom.get(g) in [str(i) for i in range(1,23)]}
variants={'historical':(set(univ),False,set()),'autosomes_only':(autosomes,False,set()),'exclude_NPM1_LAMC3':(set(univ)-fusiongenes,False,set()),'autosomes_and_exclude_NPM1_LAMC3':(autosomes-fusiongenes,False,set()),'union_exon_length_adjusted':(set(univ)&set(len75.index)&set(len38.index),True,set())}
for k,s in state_groups.items():variants['remove_'+k]=(set(univ),False,s)
components=[];contrib=[];sensitivity=[];program_scores=[];cal=[];drawrows=[];historical_errors=[]
for version,(universe,correct,remove) in variants.items():
 ids=sorted(universe);matrix=data.loc[ids].copy()
 if correct:
  matrix[patient]=matrix[patient]/len75.loc[ids];matrix[ref.columns]=matrix[ref.columns].div(len38.loc[ids],axis=0)
 ranks=(matrix.rank(method='average')-1)/(len(ids)-1)
 for sig,s in sets.items():
  up=sorted((s['up']&universe)-remove);down=sorted((s['down']&universe)-remove)
  if not up or not down:continue
  u=ranks.loc[up].mean();dn=ranks.loc[down].mean();total=u-dn;ev=total[etp];cv=total[patient]
  sensitivity.append(dict(signature=sig,version=version,up_n=len(up),down_n=len(down),removed_up=len(s['up']&universe)-len(up),removed_down=len(s['down']&universe)-len(down),universe_n=len(ids),case_score=cv,ETP_median=ev.median(),ETP_mean=ev.mean(),ETP_max=ev.max(),case_minus_ETP_median=cv-ev.median(),case_minus_ETP_mean=cv-ev.mean(),case_minus_ETP_max=cv-ev.max(),ETP_n=len(ev),case_rank_descending=1+sum(ev>cv),rank_resolution=1/(len(ev)+1),all_reference_max=total.drop(patient).max(),robust_set_size=min(len(up),len(down))>=10))
  for sample in matrix.columns:components.append(dict(signature=sig,version=version,sample_id=sample,group='case' if sample==patient else meta.loc[sample,'reference_group'],up=u[sample],down=dn[sample],total=total[sample],up_zero_fraction=(data.loc[up,sample]==0).mean(),down_zero_fraction=(data.loc[down,sample]==0).mean()))
  summed=0
  for direction,gs,sign in [('up',up,1),('down',down,-1)]:
   for g in gs:
    delta=sign*(ranks.loc[g,patient]-ranks.loc[g,etp].mean())/len(gs);summed+=delta
    contrib.append(dict(signature=sig,version=version,gene_id=g,symbol=symbol.get(g,''),chromosome=chrom.get(g,''),direction=direction,case_counts=data.loc[g,patient],case_rank=ranks.loc[g,patient],ETP_mean_rank=ranks.loc[g,etp].mean(),contribution_to_case_minus_ETP_mean=delta,Y_chromosome=chrom.get(g)=='Y',fusion_end=g in fusiongenes,development=g in state_groups['development'],inflammatory_myeloid=g in state_groups['inflammatory_myeloid'],proliferation=g in state_groups['proliferation'],case_zero=data.loc[g,patient]==0,case_CPM_below1=data.loc[g,patient]/case.iloc[:,0].sum()*1e6<1))
  assert abs(summed-(cv-ev.mean()))<1e-12
  if version=='historical' and sig.startswith('historical_'):
   old=pd.read_csv(I/'patient_reference_scores.tsv',sep='\t');old=old[old.signature==sig.removeprefix('historical_')].set_index('sample_id');error=max(abs(total-old.score));historical_errors.append(dict(signature=sig,max_abs_error=error));assert error<1e-12
 if version in ['historical','union_exon_length_adjusted']:
  for name,gs in programs.items():
   use=sorted(gs&universe)
   if not use:continue
   v=ranks.loc[use].mean()
   for sample in matrix.columns:program_scores.append(dict(program=name,version=version,sample_id=sample,group='case' if sample==patient else meta.loc[sample,'reference_group'],mean_normalized_rank=v[sample],genes=len(use),caution='annotation-membership score, not pathway activation or deconvolved state'))
save(pd.DataFrame(sensitivity),'signature_sensitivity.tsv');save(pd.DataFrame(components),'signature_component_scores.tsv');save(pd.DataFrame(contrib),'signature_gene_contributions.tsv');save(pd.DataFrame(program_scores),'patient_vs_ETP_programs.tsv')
# Fixed matching universe and exact 4x4x3 bins. Matching is conditional signature calibration, not a patient-level causal test.
ids=sorted(set(univ)&set(len38.index));mat=data.loc[ids];rank=((mat.rank()-1)/(len(ids)-1));reference=ref.loc[ids,etp];expr=np.log2(reference.div(ref[etp].sum(),axis=1).mean(axis=1)*1e6+1);length=np.log2(len38.loc[ids]);detect=(reference>0).mean(axis=1)
def bins(s,q):return pd.cut(s,bins=np.unique(np.quantile(s,np.linspace(0,1,q+1))),include_lowest=True,labels=False).fillna(0).astype(int)
strata=bins(expr,4).astype(str)+'_'+bins(length,4).astype(str)+'_'+bins(detect,3).astype(str)
save(pd.DataFrame(dict(gene_id=ids,reference_logCPM=expr.values,reference_union_length=len38.loc[ids].values,reference_detection=detect.values,stratum=strata.values)),'matched_gene_universe.tsv')
lookup={g:i for i,g in enumerate(ids)};pools={k:np.where(strata.values==k)[0] for k in strata.unique()};rmat=rank[[patient]+etp].to_numpy();rng=np.random.default_rng(seed)
for sig,s in sets.items():
 ups=sorted(s['up']&set(ids));downs=sorted(s['down']&set(ids));counts={k:(sum(strata.loc[g]==k for g in ups),sum(strata.loc[g]==k for g in downs)) for k in pools}
 obsvec=rmat[[lookup[g] for g in ups]].mean(0)-rmat[[lookup[g] for g in downs]].mean(0);observed=obsvec[0]-np.median(obsvec[1:]);stats=[]
 for draw in range(2000):
  ui=[];di=[]
  for k,(nu,nd) in counts.items():
   if nu+nd:
    chosen=rng.choice(pools[k],nu+nd,replace=False);ui.extend(chosen[:nu]);di.extend(chosen[nu:])
  v=rmat[ui].mean(0)-rmat[di].mean(0);stat=v[0]-np.median(v[1:]);stats.append(stat);drawrows.append(dict(signature=sig,draw=draw+1,statistic=stat))
 cal.append(dict(signature=sig,observed_case_minus_ETP_median=observed,draws=2000,upper_tail_p=(1+sum(np.array(stats)>=observed))/2001,random_median=np.median(stats),random_q025=np.quantile(stats,.025),random_q975=np.quantile(stats,.975),up_n=len(ups),down_n=len(downs),universe_n=len(ids),seed=seed,matching='exact quantile strata: ETP mean expression4 x exon-union length4 x detection3; no replacement; up/down disjoint',interpretation='conditional_gene_set_specificity_not_patient_causal_P'))
save(pd.DataFrame(cal),'matched_gene_set_calibration.tsv');save(pd.DataFrame(drawrows),'matched_gene_set_draws.tsv')
(P/'logs/signature_analysis_QA.json').write_text(json.dumps(dict(historical_score_reproduction=historical_errors,additive_contribution_assertions='all_pass_1e-12',universe=len(univ),ETP_n=len(etp),formal_human_signature_sizes=formal.groupby(['signature','direction']).size().to_dict().__str__(),source_count_matrices='included',length_sensitivity='separate matched-version exon-union lengths; does not remove SMARTseq/RiboZero or isoform biases'),indent=2))
print(pd.DataFrame(sensitivity)[['signature','version','case_minus_ETP_max']].to_string(index=False),flush=True)
