# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""P306: deterministic sparse reference from verified P305 count shards.

No raw-count re-parsing, label transfer, velocity, model fitting or random splits.
Per-source checkpoints are reusable only with identical inputs and parameters.
"""
from pathlib import Path
import os
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
import csv, datetime, hashlib, io, json, platform, sys
from importlib.metadata import version
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT/'phase3_mechanism/05_sources'
JOB_ID = 'P306_bm_reference_attempt01'

def rel(p): return Path(p).relative_to(ROOT).as_posix()
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def atomic(p, value):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name+'.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        f.write(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)+'\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)
def write_tsv(p, rows):
    out = io.StringIO(); w = csv.DictWriter(out, list(rows[0]), delimiter='\t', lineterminator='\n')
    w.writeheader(); w.writerows(rows); atomic(p, out.getvalue())
def frame_tsv(p, frame):
    tmp = p.with_name(p.name+'.tmp'); frame.to_csv(tmp, sep='\t', index=False, compression='gzip' if p.suffix=='.gz' else None); os.replace(tmp, p)
def h5(p, a):
    tmp = p.with_name(p.name+'.tmp'); a.write_h5ad(tmp, compression='gzip'); os.replace(tmp, p)
def current(step, next_action):
    atomic(HERE/'CURRENT_STEP.md', f'# P306\n\n[deidentified_zh_text]：{step}\n\n[deidentified_zh_text]：phase3_mechanism/05_sources/bone_marrow/readable_counts/counts_collection.json\n\n[deidentified_zh_text]：phase3_mechanism/06_bm\n\njob_id：{JOB_ID}\n\n[deidentified_zh_text]：{next_action}\n\n[deidentified_zh_text]：[deidentified_zh_text] raw count [deidentified_zh_text] pseudobulk、[deidentified_zh_text] validator、receipt。\n')
def load_json(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def main():
    (HERE/'checkpoints').mkdir(exist_ok=True)
    p = load_json(HERE/'parameters.json')
    collection_path = SOURCE/'bone_marrow/readable_counts/counts_collection.json'
    collection = load_json(collection_path)
    upstream = load_json(ROOT/'.phase3_5_control_v2/receipts/P305.json')
    assert upstream['outcome'] == 'completed'
    source_paths = [collection_path, SOURCE/'attempt02/bm_sample_metadata.tsv', ROOT/collection['annotation_path'], SOURCE/'attempt02/bm_original_sample_records.json', ROOT/'.phase3_5_control_v2/receipts/P305.json']
    source_paths += [ROOT/s['counts_path'] for s in collection['samples']]
    input_hashes = {rel(x): sha(x) for x in source_paths}
    for s in collection['samples']: assert input_hashes[s['counts_path']] == s['output_sha256']
    signature = hashlib.sha256(json.dumps({'parameters':p, 'inputs':input_hashes, 'code_sha256':sha(__file__)}, sort_keys=True).encode()).hexdigest()
    atomic(HERE/'input_hashes.json', {'input_fingerprint':p['input_fingerprint'], 'analysis_signature':signature, 'files':input_hashes, 'code_sha256':sha(__file__), 'parameters_sha256':sha(HERE/'parameters.json'), 'raw_file_provenance':load_json(SOURCE/'attempt02/input_hashes.json')})
    env = {'python':sys.version, 'executable':sys.executable, 'platform':platform.platform(), 'versions':{n:version(n) for n in ['numpy','scipy','pandas','anndata','h5py']}, 'argv':sys.argv, 'thread_environment':{k:os.environ[k] for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']}, 'randomness_used':False, 'formal_data_from_smoke':False, 'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    atomic(HERE/'environment.json', env)
    annotation = pd.read_csv(ROOT/collection['annotation_path'], sep='\t', dtype=str, keep_default_na=False).set_index('cell_id')
    assert annotation.index.is_unique
    metadata = pd.read_csv(SOURCE/'attempt02/bm_sample_metadata.tsv', sep='\t', dtype=str, keep_default_na=False).set_index('sample_id')
    gene_sets = {}; gene_order = None; original_orders = {}; gene_maps = {}; mapping_methods = {}
    for s in collection['samples']:
        gate = metadata.loc[s['sample_id'],'cell_subset']
        a = ad.read_h5ad(ROOT/s['counts_path'], backed='r')
        assert a.var_names.is_unique
        original_orders[s['sample_id']] = list(a.var_names)
        if gate in p['selected_source_gates'] and gene_order is None: gene_order = list(a.var_names)
        a.file.close()
    anchor = set(gene_order); aliases = {}
    for g in gene_order: aliases.setdefault(g.replace('-','.'),[]).append(g)
    for gsm,original in original_orders.items():
        mapped = []; methods = []
        for g in original:
            if g in anchor: target = g; method = 'exact_source_ID_identity'
            elif len(aliases.get(g,[]))==1: target = aliases[g][0]; method = 'unique_source_A_dash_to_dot_equivalence'
            else: target = g; method = 'unresolved_source_ID_preserved'
            mapped.append(target); methods.append(method)
        assert len(set(mapped))==len(mapped), (gsm,'mapped_ID_collision')
        gene_maps[gsm] = mapped; mapping_methods[gsm] = methods; gene_sets[gsm] = set(mapped)
    selected = [s for s in collection['samples'] if metadata.loc[s['sample_id'],'cell_subset'] in p['selected_source_gates']]
    common_set = set.intersection(*(gene_sets[s['sample_id']] for s in selected))
    common = [x for x in gene_order if x in common_set]
    assert common and len(selected) == 9
    atomic(HERE/'common_gene_ids.json', common)
    all_ledgers = []; ads = []; sample_stats = []
    for s in collection['samples']:
        gsm = s['sample_id']; cp = HERE/'checkpoints'/f'{gsm}.json'; dest = HERE/'checkpoints'/f'{gsm}.filtered.h5ad'; ledger_path = HERE/'checkpoints'/f'{gsm}.cell_qc.tsv.gz'
        if cp.exists():
            rec = load_json(cp)
            assert rec['analysis_signature'] == signature and rec['ledger_sha256'] == sha(ledger_path)
            ledger = pd.read_csv(ledger_path, sep='\t', keep_default_na=False)
            if rec['selected_gate']:
                assert rec['filtered_sha256'] == sha(dest)
                ads.append(ad.read_h5ad(dest))
            stats = rec['statistics']; print('REUSE', gsm, stats, flush=True)
        else:
            a = ad.read_h5ad(ROOT/s['counts_path']); x = a.X.tocsr()
            assert x.dtype.kind in 'iu' and x.data.min() >= 0
            assert int(x.sum()) == s['total_umi'] and a.n_obs == s['n_cells']
            obs = a.obs.copy(); obs.index.name = 'cell_id'
            assert obs.index.is_unique and obs.index.isin(annotation.index).all()
            for col in ['sample_id','donor_id','source_sort_population','library_id','barcode']:
                assert obs[col].astype(str).equals(annotation.loc[obs.index,col].astype(str))
            gate = metadata.loc[gsm,'cell_subset']; is_selected = gate in p['selected_source_gates']
            assert set(obs.source_sort_population.astype(str)) == {gate}
            umi = np.asarray(x.sum(axis=1)).ravel()
            detected = np.diff(x.indptr)
            mapped_ids = pd.Index(gene_maps[gsm])
            mt_mask = mapped_ids.str.startswith(p['cell_qc']['mitochondrial_prefix'])
            mt_umi = np.asarray(x[:,mt_mask].sum(axis=1)).ravel()
            mt_fraction = np.divide(mt_umi, umi, out=np.zeros(a.n_obs, dtype=float), where=umi>0)
            low_genes = detected < p['cell_qc']['min_detected_genes']; low_umi = umi < p['cell_qc']['min_umi']; high_mt = mt_fraction > p['cell_qc']['max_mitochondrial_fraction']
            qc_pass = ~(low_genes | low_umi | high_mt); keep = qc_pass & is_selected
            obs['state'] = gate; obs['state_annotation_type'] = 'source_FACS_gate'
            obs['state_resolution'] = 'source_named_progenitor_gate' if 'Donor_A' in str(obs.donor_id.iloc[0]) else 'unresolved_CD34_progenitor_enriched_gate'
            obs['biological_unit_id'] = obs.donor_id.astype(str); obs['split_group'] = obs.donor_id.astype(str)
            obs['source_total_umi'] = umi; obs['source_detected_genes'] = detected; obs['source_mito_umi'] = mt_umi; obs['source_mito_fraction'] = mt_fraction
            ledger = obs.reset_index()[['cell_id','sample_id','donor_id','library_id','barcode','source_sort_population','state','state_annotation_type','state_resolution','biological_unit_id','split_group','source_total_umi','source_detected_genes','source_mito_umi','source_mito_fraction']].copy()
            ledger['selected_gate'] = is_selected; ledger['fail_low_genes'] = low_genes; ledger['fail_low_umi'] = low_umi; ledger['fail_high_mito'] = high_mt; ledger['qc_pass'] = qc_pass; ledger['retained'] = keep
            ledger['exclusion_reason'] = ['outside_target_gates' if not is_selected else ';'.join(k for k,v in [('detected_genes_lt_200',g),('umi_lt_500',u),('mito_fraction_gt_0.20',m)] if v) for g,u,m in zip(low_genes,low_umi,high_mt)]
            frame_tsv(ledger_path, ledger)
            common_umi = int(x[:,mapped_ids.get_indexer(common)].sum())
            stats = {'sample_id':gsm, 'donor_id':str(obs.donor_id.iloc[0]), 'source_gate':gate, 'selected_gate':is_selected, 'before_cells':a.n_obs, 'after_scope_cells':a.n_obs if is_selected else 0, 'after_qc_cells':int(keep.sum()), 'fail_low_genes':int(low_genes.sum()), 'fail_low_umi':int(low_umi.sum()), 'fail_high_mito':int(high_mt.sum()), 'source_n_genes':a.n_vars, 'common_n_genes':len(common), 'source_total_umi':int(umi.sum()), 'common_gene_total_umi_before_qc':common_umi, 'noncommon_gene_umi_before_qc':int(umi.sum())-common_umi, 'mitochondrial_genes_measured':int(mt_mask.sum())}
            if is_selected:
                b = ad.AnnData(x[keep,:][:,mapped_ids.get_indexer(common)].tocsr(), obs=obs.loc[keep].copy(), var=pd.DataFrame(index=pd.Index(common,name='gene_id')))
                assert b.n_obs > 0
                b.obs['common_gene_total_umi'] = np.asarray(b.X.sum(axis=1)).ravel()
                h5(dest,b); ads.append(b)
                stats['common_gene_retained_total_umi'] = int(b.X.sum())
            rec = {'analysis_signature':signature, 'selected_gate':is_selected, 'statistics':stats, 'ledger_sha256':sha(ledger_path), 'filtered_sha256':sha(dest) if is_selected else None}
            atomic(cp,rec); print('PROCESSED', gsm, stats, flush=True)
        all_ledgers.append(ledger); sample_stats.append(stats)
        atomic(HERE/'checkpoint.json', {'task_id':'P306','job_id':JOB_ID,'analysis_signature':signature,'step':'source_QC','completed_samples':[x['sample_id'] for x in sample_stats]})
        current(f'[deidentified_zh_text] {len(sample_stats)}/11 [deidentified_zh_text] source gate [deidentified_zh_text] QC/[deidentified_zh_text]；[deidentified_zh_text] checkpoint [deidentified_zh_text] signature。', 'jobctl [deidentified_zh_text]；[deidentified_zh_text]。')
    joined = ad.concat(ads, join='inner', merge='same', uns_merge='same')
    assert joined.obs_names.is_unique and joined.var_names.tolist() == common
    cells_expressing = np.asarray((joined.X>0).sum(axis=0)).ravel()
    keep_gene = cells_expressing >= p['gene_mapping']['min_cells_expressing']
    reference = joined[:,keep_gene].copy(); reference.raw = joined
    reference.layers['counts'] = reference.X.copy()
    reference.var['source_gene_id'] = reference.var_names.astype(str)
    reference.var['mapping_method'] = 'source_A_spelling_exact_or_unique_source_punctuation_equivalence'
    reference.var['n_cells_expressing'] = cells_expressing[keep_gene]
    reference.obs['reference_total_umi'] = np.asarray(reference.X.sum(axis=1)).ravel()
    reference.obs['reference_detected_genes'] = np.diff(reference.X.indptr)
    reference.uns.update(task_id='P306',dataset='GSE117498',analysis_signature=signature,parameters_json=json.dumps(p,sort_keys=True),annotation_scope='Original FACS gates only; donor B mixed gates unresolved; not transcriptional identities',raw_count_layer='counts',X_units='raw nonnegative integer UMI counts',raw_X_scope='common genes before min-cells filter',has_spliced_unspliced=False,velocity_computed=False,patient_cells=0,biological_unit='original human donor; technical libraries and gates do not add biological n',gene_mapping='Source A spelling via exact or unique dash-to-dot source equivalence, measured panel intersection, no absent-gene imputation')
    h5(HERE/'bm_reference.h5ad',reference)
    ledger = pd.concat(all_ledgers,ignore_index=True)
    frame_tsv(HERE/'cell_qc_ledger.tsv.gz',ledger)
    annotation_out = reference.obs.reset_index(names='cell_id'); frame_tsv(HERE/'cell_annotations.tsv.gz',annotation_out)
    kept_map = dict(zip(common,keep_gene)); detected_map = dict(zip(common,cells_expressing))
    union = sorted(set.union(*gene_sets.values()))
    panels = {}
    for gsm,original in original_orders.items(): panels.setdefault(tuple(original),[]).append(gsm)
    mapping = []
    for original,gsms in panels.items():
        gsm = gsms[0]
        for source_id,g,method in zip(original,gene_maps[gsm],mapping_methods[gsm]):
            mapping.append({'source_gene_id':source_id,'gene_id':g,'mapping_method':method,'measured_source_samples':';'.join(gsms),'common_selected_panel':g in common_set,'retained_gene':bool(kept_map.get(g,False)),'cells_expressing_in_selected_qc_pass':int(detected_map[g]) if g in common_set else '', 'exclusion_reason':'not_measured_in_all_selected_panels' if g not in common_set else ('detected_in_lt_3_retained_cells' if not kept_map[g] else '')})
    write_tsv(HERE/'gene_id_mapping.tsv',mapping)
    groups = sorted(set(zip(reference.obs.donor_id.astype(str),reference.obs.state.astype(str))))
    pb = []; sample_map = []; coverage = []
    for donor,state in groups:
        mask = (reference.obs.donor_id.astype(str)==donor)&(reference.obs.state.astype(str)==state)
        subset = reference.obs.loc[mask]; counts = np.asarray(reference.layers['counts'][mask.to_numpy(),:].sum(axis=0)).ravel()
        sid = donor.replace('::','__')+'__'+state
        pb.append(counts)
        sample_map.append({'pseudobulk_id':sid,'donor_id':donor,'state':state,'state_annotation_type':'source_FACS_gate','biological_unit_id':donor,'n_cells':int(mask.sum()),'sample_ids':';'.join(sorted(set(subset.sample_id.astype(str)))),'technical_libraries':';'.join(sorted(set(subset.sample_id.astype(str)+':L'+subset.library_id.astype(str)))),'total_counts':int(counts.sum()),'age_group':'adult','disease':'healthy','patient':False,'state_replication_across_donors':False})
        coverage.append({'donor_id':donor,'state':state,'n_cells':int(mask.sum()),'resolution':str(subset.state_resolution.iloc[0]),'matched_state_other_donor':False})
    pb_array = np.stack(pb,axis=1)
    pb_frame = pd.DataFrame(pb_array,columns=[r['pseudobulk_id'] for r in sample_map]); pb_frame.insert(0,'gene_id',reference.var_names)
    frame_tsv(HERE/'bm_pseudobulk.tsv.gz',pb_frame)
    write_tsv(HERE/'bm_pseudobulk_samples.tsv',sample_map); write_tsv(HERE/'state_coverage.tsv',coverage); write_tsv(HERE/'filtering_by_sample.tsv',sample_stats)
    split = {'biological_unit':'original donor','donor_count':int(reference.obs.donor_id.nunique()),'cell_random_split':False,'models_fitted':False,'folds':[{'fold':'A_to_B','train_donors':['GSE117498::Donor_A'],'test_donors':['GSE117498::Donor_B']},{'fold':'B_to_A','train_donors':['GSE117498::Donor_B'],'test_donors':['GSE117498::Donor_A']}],'status':'whole-donor folds preserved for future exploratory use only; not executed in P306','limitations':'No matched named source gate exists across donors; donor, FACS panel and source gene panel are confounded. Two folds are not independent experiments; no unbiased same-state cross-donor validation can be claimed.'}
    atomic(HERE/'donor_splits.json',split)
    qc = {'task_id':'P306','input_fingerprint':p['input_fingerprint'],'analysis_signature':signature,'n_obs':reference.n_obs,'n_vars':reference.n_vars,'donor_count':int(reference.obs.donor_id.nunique()),'has_raw_counts':True,'counts_min':int(min(0,reference.X.data.min())),'counts_max':int(reference.X.data.max()),'counts_dtype':str(reference.X.dtype),'counts_nonnegative_integer':bool(reference.X.dtype.kind in 'iu' and reference.X.data.min()>=0),'raw_count_layer':'counts','raw_X_n_vars':joined.n_vars,'source_cells':int(len(ledger)),'scope_cells_before_qc':int(ledger.selected_gate.astype(bool).sum()),'scope_excluded_cells':int((~ledger.selected_gate.astype(bool)).sum()),'qc_excluded_selected_cells':int((ledger.selected_gate.astype(bool)&~ledger.retained.astype(bool)).sum()),'source_genes_union':len(union),'common_selected_genes_before_prevalence_filter':len(common),'genes_removed_by_prevalence_filter':int((~keep_gene).sum()),'reference_total_umi':int(reference.X.sum()),'common_gene_total_umi_after_cell_qc':int(joined.X.sum()),'umi_removed_by_gene_prevalence_filter':int(joined.X.sum()-reference.X.sum()),'pseudobulk_columns':len(groups),'pseudobulk_total_counts':int(pb_array.sum()),'sample_statistics':sample_stats,'experimental_unit':'Two original adult healthy human donors; each source FACS gate/library is a nested observation, not a new donor.','split_file':rel(HERE/'donor_splits.json'),'cell_random_split':False,'age_years':'not_reported','clinical_treatment':'not_reported','has_spliced_unspliced':False,'velocity_computed':False,'patient_cells':0,'paired_multiome':False,'scope':'Static early marrow HSPC and adjacent branch reference from source FACS populations; named myeloid and lymphoid progenitor gates only in donor A; donor B CD34+ / CD34low mixtures remain unresolved. No mature lineage, thymic T commitment, patient single-cell, temporal direction, fate probability or velocity inferred.','limitations':['Two adult donors cannot represent pediatric normal marrow.','Donor and FACS panel are confounded; no matched-state cross-donor replication.','Source A spelling with locally verified unique punctuation mapping; legacy identifiers preserved, no unsupported HGNC or Ensembl resolution.','Different original measured gene panels require intersection, with explicit excluded-gene/UMI accounting.','Cell QC is fixed before formal analysis; doublet calling and upper-count filtering not performed.','Expression-only counts do not supply spliced/unspliced kinetics or causal differentiation ability.','Excluded CD34-negative gates mean incomplete marrow branch coverage, including no complete basophil lineage reference.'],'parameters_path':rel(HERE/'parameters.json')}
    assert qc['source_cells']==21412 and qc['donor_count']==2
    assert qc['source_cells']==qc['scope_excluded_cells']+qc['qc_excluded_selected_cells']+qc['n_obs']
    assert int(pb_array.sum())==int(reference.layers['counts'].sum())
    atomic(HERE/'bm_qc.json',qc)
    outputs = [HERE/n for n in ['bm_reference.h5ad','bm_pseudobulk.tsv.gz','bm_qc.json','cell_qc_ledger.tsv.gz','cell_annotations.tsv.gz','gene_id_mapping.tsv','bm_pseudobulk_samples.tsv','state_coverage.tsv','filtering_by_sample.tsv','donor_splits.json']]
    atomic(HERE/'output_hashes.json', {rel(x):sha(x) for x in outputs})
    atomic(HERE/'checkpoint.json', {'task_id':'P306','job_id':JOB_ID,'analysis_signature':signature,'step':'analysis_complete_pending_independent_validation','outputs':{rel(x):sha(x) for x in outputs}})
    current(f'[deidentified_zh_text]：{reference.n_obs} [deidentified_zh_text]、{reference.n_vars} [deidentified_zh_text]、2 [deidentified_zh_text]、{len(groups)} donor×gate pseudobulk。', '[deidentified_zh_text] validate_science.py --task P306 --project ./workspace；[deidentified_zh_text] receipt。')
    print('ANALYSIS_COMPLETE',json.dumps({k:v for k,v in qc.items() if k!='sample_statistics'},ensure_ascii=True),flush=True)

if __name__=='__main__': main()
