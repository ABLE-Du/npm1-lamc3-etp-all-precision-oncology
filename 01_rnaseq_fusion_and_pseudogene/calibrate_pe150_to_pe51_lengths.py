# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Actual positive-enriched case reads cropped at their real 5' starts; no synthetic biology data."""
from pathlib import Path
import subprocess,json,csv,hashlib
P=Path('./workspace/phase2_driver_20261117');W=P.parent;C=P/'controls';C.mkdir(exist_ok=True)
def linux(p):return './workspace/'+str(p.relative_to(Path('./workspace/'))).replace('\\','/')
source=[W/'fusion'/f'target_junction_scan.R{i}.fastq' for i in [1,2]];records=[]
for f in source:
 z=f.read_text(encoding='ascii').splitlines();assert len(z)%4==0;records.append([z[i:i+4] for i in range(0,len(z),4)])
assert len(records[0])==len(records[1])==321
for mates in records:
 assert all(len(r[1])==len(r[3])==150 for r in mates)
rows=[];runs=[]
for length in [40,51,75,100,150]:
 files=[]
 for mate,rr in enumerate(records,1):
  f=C/f'actual_case_prefix{length}.R{mate}.fastq';f.write_text(''.join('\n'.join([r[0],r[1][:length],r[2],r[3][:length]])+'\n' for r in rr),encoding='ascii',newline='\n');files.append(f)
 out=P/'logs'/f'case_control_prefix{length}.json';cmd=['wsl','-d','Ubuntu','--',linux(P/'tools/junction_scan_v2'),linux(files[0]),linux(files[1]),linux(P/'metadata/frozen_junction_40nt.txt'),linux(out)];subprocess.run(cmd,check=True);q=json.loads(out.read_text());runs.append(dict(length=length,command=cmd,input_SHA256=[hashlib.sha256(f.read_bytes()).hexdigest() for f in files]))
 rows.append(dict(read_length=length,input_enriched_fragments=q['fragments'],candidate_fragments=q['candidate_fragments'],Q20_candidate_fragments=q['Q20_candidate_fragments'],candidate_reads=q['candidate_reads'],method='real150ntcase_read_5prime_prefix_crop_bothmates',interpretation='retention of fixed40nt window under read cropping; not public-sample biological LoD or independent validation'))
full=next(r['candidate_fragments'] for r in rows if r['read_length']==150);assert full==216
for r in rows:r['fraction_of_150nt_panel_positive_fragments_retained']=r['candidate_fragments']/full
with (P/'tables/real_control_readlength_calibration.tsv').open('w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
(P/'logs/real_control_length_provenance.json').write_text(json.dumps(dict(source_files=[dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in source],runs=runs,scope='real case enriched positive control; synthetic mismatch tests not used; cropped FASTQ and read names excluded from review ZIP'),indent=2),encoding='utf-8')
print(json.dumps(rows,ensure_ascii=False,indent=2))
