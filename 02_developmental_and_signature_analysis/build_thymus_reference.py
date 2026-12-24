# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Build the Park early thymus reference from actual staged integer counts.

The full legacy CSR is checked in bounded blocks; only prespecified labelled
early/adjacent cells are retained. No normalized annotation X is used.
"""
from pathlib import Path
import os
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
import datetime, hashlib, json, sys, platform, shutil
from importlib.metadata import version
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import psutil

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
PROJECT=HERE.parents[2]
JOB='P307_park_reference_20261123_attempt02'
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(q,p)
def tsv(p,df,index=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp')
    df.to_csv(q,sep='\t',index=index,compression='gzip' if p.suffix=='.gz' else None);os.replace(q,p)
def truth(s):return s.astype(str).str.lower().eq('true').to_numpy()
def checkpoint(stage,**values):
    dump(HERE/'REFERENCE_STATUS.json',dict(utc=now(),job_id=JOB,stage=stage,**values))
def preserve(p):
    if p.exists():
        dest=HERE/'history'/f'{sha(p)[:16]}_{p.name}';dest.parent.mkdir(exist_ok=True)
        if not dest.exists():shutil.copy2(p,dest)
        assert sha(dest)==sha(p)

def main():
    params=json.loads((HERE/'FROZEN_REFERENCE_PROTOCOL.json').read_text())
    evidence=json.loads((HERE/'intake/input_hashes.json').read_text())
    assert len(evidence)==3 and all(x['official_MD5_match'] for x in evidence)
    for x in evidence:
        p=OUT/'inputs'/x['filename'];assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256']
    raw=OUT/'inputs/HTA07.A01.v02.entire_data_raw_count'
    ap=HERE/'annotation_audit/cell_annotation.tsv.gz';vp=HERE/'intake/raw_var_metadata.tsv.gz'
    protected=[PROJECT/'.phase3_5_control_v2/state.json',PROJECT/'.phase3_5_control_v2/PROGRESS.md',PROJECT/'codex_continuity_v2/plan.local.json',PROJECT/'codex_continuity_v2/jobctl.py',PROJECT/'codex_continuity_v2/validate_science.py',OUT/'acquisition_result.json']
    identity={'code':sha(__file__),'protocol':sha(HERE/'FROZEN_REFERENCE_PROTOCOL.json'),'annotations':sha(ap),'var':sha(vp),'raw_inputs':evidence}
    signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    before={str(p.relative_to(PROJECT)):sha(p) for p in protected}
    dump(HERE/'REFERENCE_INPUT_IDENTITY.json',dict(signature=signature,inputs=identity,protected_before=before))
    dump(HERE/'REFERENCE_ENVIRONMENT.json',dict(utc=now(),argv=sys.argv,executable=sys.executable,python=sys.version,platform=platform.platform(),versions={k:version(k) for k in ['numpy','scipy','pandas','anndata','h5py','psutil']},memory=psutil.virtual_memory()._asdict(),disk=psutil.disk_usage(str(PROJECT))._asdict(),gpu_used=False,threads=2))
    o=pd.read_csv(ap,sep='\t',keep_default_na=False)
    v=pd.read_csv(vp,sep='\t',dtype=str,keep_default_na=False)
    assert o.cell_id.is_unique and np.array_equal(o.raw_row.to_numpy(),np.arange(len(o)))
    assert v.GeneID.is_unique and v.GeneID.str.match(r'^ENSG\d+(\.\d+)?$').all()
    assert len(v)==33694 and len(o)==272554
    assert set(params['states']).issubset(set(o.state_annotation)), 'Frozen state label missing from actual source'
    assert len(params['states'])==7 and params['states'][-1]=='\u03b1\u03b2T(entry)'
    dump(HERE/'FROZEN_STATE_LABEL_CHECK.json', {'labels':params['states'],'raw_counts':{s:int(o.state_annotation.eq(s).sum()) for s in params['states']},'codepoints':{s:[hex(ord(c)) for c in s] for s in params['states']}})
    target=(o.state_annotation.isin(params['states']).to_numpy() & truth(o.annotation_matched) & o.tissue.eq('TH').to_numpy() & o.age_group.isin(['postnatal','fetal']).to_numpy())
    mt=v.GeneName.str.startswith('MT-').to_numpy();assert mt.sum()>0
    cpdir=HERE/'checkpoints_attempt02';cpdir.mkdir(exist_ok=True)
    allmetrics=[];chunks=[];global_total=0;full_stored=0;full_clean=0
    checkpoint('checking_raw_CSR',input_rows=len(o),target_before_qc=int(target.sum()))
    with h5py.File(raw,'r') as h:
        shape=tuple(h['X'].attrs['h5sparse_shape']);assert shape==(len(o),len(v))
        assert h['X'].attrs['h5sparse_format'] in ['csr',b'csr']
        ip=h['X/indptr'][:].astype(np.int64)
        assert len(ip)==len(o)+1 and ip[0]==0 and (np.diff(ip)>=0).all()
        assert int(ip[-1])==len(h['X/data'])==len(h['X/indices'])
        for lo in range(0,len(o),params['row_chunk_size']):
            hi=min(len(o),lo+params['row_chunk_size']);stem=f'rows_{lo:06d}_{hi:06d}'
            paths={k:cpdir/(stem+s) for k,s in [('record','.json'),('matrix','.npz'),('metrics','.tsv.gz'),('rows','.npy')]}
            if paths['record'].exists():
                r=json.loads(paths['record'].read_text());assert r['signature']==signature
                for k in ['matrix','metrics','rows']:assert sha(paths[k])==r['hashes'][k]
                m=pd.read_csv(paths['metrics'],sep='\t');print('REUSE',stem,r['retained_cells'],flush=True)
            else:
                a,b=int(ip[lo]),int(ip[hi]);data=h['X/data'][a:b];ix=h['X/indices'][a:b]
                assert np.isfinite(data).all() and (data>=0).all() and np.equal(data,np.rint(data)).all(),(lo,'not raw integer counts')
                assert (ix>=0).all() and (ix<len(v)).all() and (data<np.iinfo(np.int32).max).all()
                x=sp.csr_matrix((data.astype(np.int64),ix,ip[lo:hi+1]-a),shape=(hi-lo,len(v)))
                stored=x.nnz;x.sum_duplicates();x.eliminate_zeros();x.sort_indices()
                assert x.has_canonical_format and (x.data>=0).all()
                assert (x.data<np.iinfo(np.int32).max).all()
                x=x.astype(np.int32)
                counts=np.asarray(x.sum(axis=1,dtype=np.int64)).ravel()
                genes=np.diff(x.indptr);mc=np.asarray(x[:,mt].sum(axis=1,dtype=np.int64)).ravel()
                mf=np.divide(mc,counts,out=np.full(len(counts),np.nan),where=counts>0)
                source_doublet=truth(o.iloc[lo:hi].source_doublet)
                q=(genes>=params['qc']['min_genes'])&(counts>=params['qc']['min_umi'])&(mf<=params['qc']['max_mt_fraction'])&(~source_doublet)
                keep=q&target[lo:hi]
                m=pd.DataFrame({'raw_row':np.arange(lo,hi),'total_umi':counts,'n_genes':genes,'mt_umi':mc,'mt_fraction':mf,'target_state_and_metadata':target[lo:hi],'source_doublet':source_doublet,'low_genes':genes<params['qc']['min_genes'],'low_umi':counts<params['qc']['min_umi'],'high_mt':mf>params['qc']['max_mt_fraction'],'qc_pass':q,'retained':keep,'strict_mt10_pass':keep&(mf<=.1)})
                tsv(paths['metrics'],m)
                sp.save_npz(paths['matrix'],x[keep],compressed=True);np.save(paths['rows'],np.arange(lo,hi)[keep])
                r={'signature':signature,'range':[lo,hi],'checked_cells':hi-lo,'raw_total_umi':int(counts.sum()),'stored_values':int(stored),'clean_nnz':int(x.nnz),'retained_cells':int(keep.sum()),'retained_umi':int(counts[keep].sum()),'hashes':{k:sha(paths[k]) for k in ['matrix','metrics','rows']}}
                dump(paths['record'],r);print('CHECKED',stem,r['retained_cells'],flush=True)
            global_total+=r['raw_total_umi'];full_stored+=r['stored_values'];full_clean+=r['clean_nnz']
            allmetrics.append(m);chunks.append(paths)
            checkpoint('checking_raw_CSR',checked_through=hi,input_rows=len(o),retained_cells=sum(int(z.retained.sum()) for z in allmetrics))
    metrics=pd.concat(allmetrics,ignore_index=True);assert np.array_equal(metrics.raw_row.to_numpy(),o.raw_row.to_numpy())
    ledger=pd.concat([o,metrics.drop(columns=['raw_row','source_doublet'])],axis=1)
    tsv(HERE/'cell_filtering_ledger.tsv.gz',ledger)
    kept=ledger.loc[ledger.retained].copy();assert len(kept)>0
    kept['state']=kept['state_annotation']
    # Counts and detection are recomputed from actual X; source metrics are audited, not substituted.
    metric_audit={'n_counts_mismatches':int((ledger.total_umi!=ledger.source_n_counts).sum()),'n_genes_mismatches':int((ledger.n_genes!=ledger.source_n_genes).sum()),'max_mt_fraction_absolute_difference':float(np.max(np.abs(ledger.mt_fraction-ledger.source_mito_fraction))),'source_metrics_used_for_filtering':False}
    dump(HERE/'SOURCE_METRIC_COMPARISON.json',metric_audit)
    keys=sorted(set(zip(kept.donor_id,kept.state)))
    mapping={key:i for i,key in enumerate(keys)}
    counts=np.zeros((len(keys),len(v)),dtype=np.int64)
    matched=np.zeros_like(counts);strict=np.zeros_like(counts)
    gene_cells=np.zeros(len(v),dtype=np.int64);matrix_parts=[];row_parts=[]
    for paths in chunks:
        xx=sp.load_npz(paths['matrix']).tocsr();rr=np.load(paths['rows']);assert len(rr)==xx.shape[0]
        sub=ledger.iloc[rr];codes=np.asarray([mapping[(d,s)] for d,s in zip(sub.donor_id,sub.state_annotation)])
        for g in np.unique(codes):
            sel=codes==g;counts[g]+=np.asarray(xx[sel].sum(axis=0,dtype=np.int64)).ravel()
            sm=sel&truth(sub.metadata_sample_matched)
            st=sel&truth(sub.strict_mt10_pass)
            if sm.any():matched[g]+=np.asarray(xx[sm].sum(axis=0,dtype=np.int64)).ravel()
            if st.any():strict[g]+=np.asarray(xx[st].sum(axis=0,dtype=np.int64)).ravel()
        gene_cells+=np.asarray((xx>0).sum(axis=0)).ravel().astype(np.int64)
        matrix_parts.append(xx);row_parts.append(rr)
    matrix=sp.vstack(matrix_parts,format='csr');del matrix_parts
    rows=np.concatenate(row_parts);assert np.array_equal(rows,kept.raw_row.to_numpy())
    assert int(matrix.sum(dtype=np.int64))==int(kept.total_umi.sum())==int(counts.sum())
    sample_rows=[]
    for g,(donor,state) in enumerate(keys):
        sub=kept[(kept.donor_id==donor)&(kept.state==state)]
        row={'pseudobulk_id':f'THYPB{g+1:04d}','donor_id':donor,'state':state,'n_cells':len(sub),'sample_id':';'.join(sorted(sub.sample_id.unique())),'file_ids':';'.join(sorted(sub.file_id.unique())),'method_raw':';'.join(sorted(sub.method_raw.unique())),'method_xlsx':';'.join(sorted(sub.method_xlsx.unique())),'method_conflict_cells':int(truth(sub.method_conflict).sum()),'metadata_sample_matched_cells':int(truth(sub.metadata_sample_matched).sum()),'strict_mt10_cells':int(truth(sub.strict_mt10_pass).sum()),'total_umi':int(counts[g].sum()),'eligible_primary20':len(sub)>=20,'eligible_sensitivity50':len(sub)>=50}
        for c in ['age_group','age_class','age_original','donor_stage','tissue']:
            assert sub[c].nunique()==1,(donor,c);row[c]=sub[c].iloc[0]
        sample_rows.append(row)
    meta=pd.DataFrame(sample_rows)
    for p in [OUT/'thymus_reference.h5ad',OUT/'thymus_pseudobulk.tsv.gz',OUT/'thymus_qc.json',OUT/'us_availability.json',OUT/'thymus_pseudobulk_samples.tsv',OUT/'thymus_gene_mapping.tsv']:
        preserve(p)
    tsv(OUT/'thymus_pseudobulk_samples.tsv',meta)
    gene=pd.DataFrame({'gene_id':v.GeneID,'stable_gene_id':v.GeneID.str.replace(r'\.\d+$','',regex=True),'source_feature_id':v['index'],'symbol':v.GeneName,'symbol_is_unique':~v.GeneName.duplicated(keep=False),'measured_in_source':True,'cells_expressing_retained':gene_cells,'expressed_in_at_least3_retained_cells':gene_cells>=3,'mapping':'exact_original_GeneID; no external alias; no symbol collapse'})
    assert gene.stable_gene_id.is_unique
    tsv(OUT/'thymus_gene_mapping.tsv',gene)
    df=pd.DataFrame(counts.T,index=gene.gene_id,columns=meta.pseudobulk_id);df.index.name='gene_id';tsv(OUT/'thymus_pseudobulk.tsv.gz',df,index=True)
    for label,data,ncol in [('metadata_matched',matched,'metadata_sample_matched_cells'),('strict_mt10',strict,'strict_mt10_cells')]:
        smeta=meta.copy();smeta['main_qc_n_cells']=smeta.n_cells;smeta['n_cells']=smeta[ncol]
        smeta['total_umi']=data.sum(axis=1);smeta['eligible_primary20']=smeta.n_cells>=20;smeta['eligible_sensitivity50']=smeta.n_cells>=50
        nonempty=smeta.n_cells>0;smeta=smeta.loc[nonempty].copy()
        df=pd.DataFrame(data[nonempty].T,index=gene.gene_id,columns=smeta.pseudobulk_id);df.index.name='gene_id'
        tsv(HERE/f'thymus_pseudobulk_{label}.tsv.gz',df,index=True);tsv(HERE/f'thymus_pseudobulk_{label}_samples.tsv',smeta)
    obs=kept.set_index('cell_id').copy();obs.index.name='cell_id'
    obs['pseudobulk_id']=[meta.pseudobulk_id.iloc[mapping[(d,s)]] for d,s in zip(obs.donor_id,obs.state)]
    for c in obs.columns:
        if obs[c].dtype.kind in 'OUS':obs[c]=obs[c].fillna('').astype(str).astype('category')
    var=gene.set_index('gene_id');var.index.name='gene_id'
    for c in var.columns:
        if var[c].dtype.kind in 'OUS':var[c]=pd.Series(var[c].fillna('').astype(str).to_numpy(dtype=object),index=var.index,dtype=object)
    a=ad.AnnData(X=matrix,obs=obs,var=var)
    a.layers['counts']=matrix
    a.uns['source']='Park human thymus, Zenodo5500511; raw count source identity in REFERENCE_INPUT_IDENTITY.json'
    a.uns['parameters_json']=json.dumps(params,ensure_ascii=False)
    a.uns['analysis_signature']=signature
    a.uns['not_velocity']='No measured spliced/unspliced layers in delivered raw source. No expression-derived velocity.'
    a.uns['count_semantics']='X and layers/counts are identical unnormalized integer counts; all source genes retained; no gene-prevalence filter'
    checkpoint('writing_verified_reference',n_obs=a.n_obs,n_vars=a.n_vars,pseudobulk_groups=len(meta),memory_available=psutil.virtual_memory().available)
    tmp=OUT/'thymus_reference.h5ad.tmp';a.write_h5ad(tmp,compression='gzip');os.replace(tmp,OUT/'thymus_reference.h5ad')
    by_state=kept.groupby(['age_group','age_class','state'],observed=True).agg(n_cells=('cell_id','size'),donor_count=('donor_id','nunique')).reset_index();tsv(OUT/'thymus_state_coverage.tsv',by_state)
    eligibility=meta.groupby(['age_group','age_class','state'],observed=True).agg(donor_count=('donor_id','nunique'),eligible20=('eligible_primary20','sum'),eligible50=('eligible_sensitivity50','sum'),n_cells=('n_cells','sum')).reset_index();tsv(HERE/'pseudobulk_coverage.tsv',eligibility)
    filt=ledger.groupby(['sample_id','donor_id','age_group','age_class','state_annotation'],observed=True).agg(input_cells=('cell_id','size'),selected_before_qc=('target_state_and_metadata','sum'),source_doublets=('source_doublet','sum'),low_genes=('low_genes','sum'),low_umi=('low_umi','sum'),high_mt=('high_mt','sum'),retained_cells=('retained','sum')).reset_index();tsv(OUT/'thymus_filtering_by_sample_state.tsv',filt)
    qc={'utc':now(),'task_id':'P307','job_id':JOB,'input_fingerprint':signature,'n_obs':a.n_obs,'n_vars':a.n_vars,'donor_count':int(obs.donor_id.nunique()),'has_raw_counts':True,'counts_min':0,'stored_nonzero_min':int(matrix.data.min()),'counts_max':int(matrix.data.max()),'input_cells':len(o),'input_donors':int(o.donor_id.nunique()),'input_genes':len(v),'input_stored_values_checked':full_stored,'input_clean_nnz':full_clean,'input_total_umi':global_total,'retained_total_umi':int(counts.sum()),'input_annotated_cells':int(truth(o.annotation_matched).sum()),'unannotated_excluded':int((~truth(o.annotation_matched)).sum()),'target_before_qc':int(target.sum()),'target_qc_excluded':int(target.sum()-len(kept)),'pseudobulk_groups':len(meta),'pseudobulk_primary_eligible20':int(meta.eligible_primary20.sum()),'pseudobulk_sensitivity_eligible50':int(meta.eligible_sensitivity50.sum()),'retained_by_age_class':kept.groupby('age_class').size().to_dict(),'donors_by_age_class':kept.groupby('age_class').donor_id.nunique().to_dict(),'experimental_unit':'source donor x exact published state; same donor states remain correlated','raw_layer':'layers/counts; identical to X','gene_rule':'all original unique Ensembl GeneIDs retained including measured all-zero genes; duplicated symbols not merged','cell_qc':params['qc'],'source_metrics_comparison':metric_audit,'patient_cells':0,'patient_n_in_downstream_projection':1,'velocity_executed':False,'limitations':['Age and sort/method composition vary; no batch correction or cell-origin classifier.','Original sample method metadata conflicts retained, no silent overwrite.','A45 lacks fig1 annotations and is excluded; no guessed state.','ETP >=20 postnatal coverage may be adult only; see actual eligibility table.']}
    dump(OUT/'thymus_qc.json',qc)
    dump(OUT/'us_availability.json',{'utc':now(),'task_id':'P307','status':'verified_delivered_static_reference_without_spliced_unspliced','spliced_present':False,'unspliced_present':False,'barcode_matched_us':False,'source_raw_keys':['X','obs','uns','var'],'inspected_evidence':'recovery_20261123/intake H5AD metadata inventory; no u/s layers in actual raw source','has_raw_counts':True,'raw_counts_are_not_us':True,'velocity_executed':False,'scope':'Delivered files only; not a claim that original FASTQ/BAM cannot support separate splicing quantification.'})
    integrity={p.name:{'before':before[str(p.relative_to(PROJECT))],'after':sha(p)} for p in protected};assert all(x['before']==x['after'] for x in integrity.values())
    assert sha(ap)==identity['annotations'] and sha(vp)==identity['var']
    for x in evidence:assert sha(OUT/'inputs'/x['filename'])==x['sha256']
    dump(HERE/'PROTECTED_INTEGRITY.json',integrity)
    outputs=[OUT/'thymus_reference.h5ad',OUT/'thymus_pseudobulk.tsv.gz',OUT/'thymus_qc.json',OUT/'us_availability.json',OUT/'thymus_pseudobulk_samples.tsv',OUT/'thymus_gene_mapping.tsv',HERE/'cell_filtering_ledger.tsv.gz',HERE/'thymus_pseudobulk_metadata_matched.tsv.gz',HERE/'thymus_pseudobulk_strict_mt10.tsv.gz',HERE/'thymus_pseudobulk_metadata_matched_samples.tsv',HERE/'thymus_pseudobulk_strict_mt10_samples.tsv',HERE/'pseudobulk_coverage.tsv']
    dump(HERE/'REFERENCE_OUTPUT_MANIFEST.json',[{'path':str(p.relative_to(PROJECT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in outputs])
    checkpoint('COMPUTED_AWAITING_INDEPENDENT_VALIDATION',n_obs=a.n_obs,n_vars=a.n_vars,donors=int(obs.donor_id.nunique()),pseudobulk_groups=len(meta),raw_input_unchanged=True)
    print(json.dumps(qc,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
