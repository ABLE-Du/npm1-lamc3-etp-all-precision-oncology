# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Independent finite sequence/quality check of the refined certificate table."""
from pathlib import Path
import csv, json, hashlib
from functools import lru_cache

W=Path('./workspace')
B=W/'fusion/full_target_evidence/P27_origin_audit'
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))
def rc(s): return s.translate(str.maketrans('ACGTN','TGCAN'))[::-1]
refs={}
for line in (B/'actual_three_origin_templates.fa').read_text().splitlines():
    if line.startswith('>'): key=line[1:];refs[key]=''
    else: refs[key]+=line.strip()
@lru_cache(None)
def semiglobal(q,r):
    prev=[0]*(len(r)+1)
    for i,a in enumerate(q,1):
        cur=[i]
        for j,b in enumerate(r,1):
            cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(a!=b)))
        prev=cur
    return min(prev)
def best(q,r): return min(semiglobal(q,r),semiglobal(q,rc(r)))
reads={}
for r in rows(B/'actual41_fragment_reads.tsv'):
    reads.setdefault(r['QNAME'],[]).append(r)
cert=rows(W/'fusion/NPM1_refined_P7_P27_origin_certificates.tsv')
assert len(cert)==len({r['QNAME'] for r in cert})==32
assert len(reads)==41 and sum(map(len,reads.values()))==82
checks=[]
field_discrepancies=[]
for r in cert:
    out={'QNAME':r['QNAME']}
    for prefix,refkey in [('original_P7','full_P7'),('new_P27','full_P27')]:
        marker=r[prefix+'_marker30']
        assert len(marker)==30 and marker in refs['native_NPM1_prefix']
        actual_qualities=[]
        for read in reads[r['QNAME']]:
            for seq,qual in [(read['sequence'],read['qualities']), (rc(read['sequence']),read['qualities'][::-1])]:
                start=seq.find(marker)
                while start>=0:
                    actual_qualities.append(min(ord(q)-33 for q in qual[start:start+30]))
                    start=seq.find(marker,start+1)
        assert actual_qualities and max(actual_qualities)>=30
        distance=best(marker,refs[refkey])
        assert distance>=3
        if distance!=int(r[prefix+'_marker_best_complete_gene_edit']):
            field_discrepancies.append({'QNAME':r['QNAME'],'field':prefix+'_marker_best_complete_gene_edit','independent':distance,'reported':int(r[prefix+'_marker_best_complete_gene_edit'])})
        assert max(actual_qualities)==int(r[prefix+'_marker_minBQ'])
        out[prefix+'_recalculated_best_edit']=distance
        out[prefix+'_raw_read_minBQ']=max(actual_qualities)
    assert int(r['P7_pair_edit_minus_native'])>=3 and int(r['P27_pair_edit_minus_native'])>=3
    checks.append(out)
paths=[B/'actual_three_origin_templates.fa',B/'actual41_fragment_reads.tsv',W/'fusion/NPM1_refined_P7_P27_origin_certificates.tsv',Path(__file__)]
result={'source_class':'[deidentified_zh_text]','method':'Independent Python Levenshtein semiglobal recurrence, both reference orientations; exact marker and Q30 checked against cached actual read sequences/qualities. Pair-score thresholds checked from source table, not independently recomputed here.', 'certificate_count':len(cert),'actual_cached_pairs':len(reads),'actual_cached_reads':82,'all_markers_exact_NPM1_and_actual_reads':True,'all_marker_minBQ_at_least30':True,'all_target_complete_pseudogene_best_edits_at_least3':True,'reported_edit_fields_match_independent':not field_discrepancies,'field_discrepancies':field_discrepancies,'exhaustive_all_homolog_search':False,'checks':checks,'source_sha256':{str(p.relative_to(W)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
(W/'fusion/REFINED_ORIGIN_INDEPENDENT_QC.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
assert not field_discrepancies, field_discrepancies
print('PASS: 32 certificates;64 actual-read Q30 markers;independent complete-P7/P27 distances')
