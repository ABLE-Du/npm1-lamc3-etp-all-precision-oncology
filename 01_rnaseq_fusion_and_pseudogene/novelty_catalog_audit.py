# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

from pathlib import Path
import re,json,hashlib,urllib.request,urllib.parse,datetime,csv
import openpyxl
P=Path('./workspace/phase2_driver_20261117');M=P/'metadata';out=[]
def row(source,query,scope,result,path,url):out.append(dict(date='2026-11-17',source=source,query=query,scope=scope,result=result,path=path,url=url,evidence='external_catalog_or_publication_not_raw_read_recurrence'))
html=(M/'Mitelman_data_browser.html').read_text(encoding='utf-8');pairs=sorted(set(re.findall(r'([A-Za-z0-9_.-]+)::([A-Za-z0-9_.-]+)',html)))
with (P/'tables/Mitelman_observed_gene_pair_list.tsv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f,delimiter='\t');w.writerow(['gene1','gene2']);w.writerows(pairs)
matches=[p for p in pairs if 'LAMC3' in p or 'NPM1' in p];exact=[p for p in pairs if set(p)=={'NPM1','LAMC3'}]
row('Mitelman data-browser embedded gene-fusion list','NPM1::LAMC3;LAMC3::NPM1;NPM1 and LAMC3 partner lists',f'{len(pairs)} distinct literal gene pairs in full downloaded page',json.dumps(dict(exact_pairs=exact,relevant_pairs=matches)),str(M/'Mitelman_data_browser.html'),'https://mitelmandatabase.isb-cgc.org/data_browser')
hits=[];sheetcounts=[];w=openpyxl.load_workbook(M/'Polonen2024_supplement.xlsx',read_only=True,data_only=True)
for s in w:
 n=0
 for rowcells in s:
  n+=1;vals=[c.value for c in rowcells];strings=[str(v) if v is not None else '' for v in vals]
  if any(re.search(r'\bLAMC3\b',v,re.I) for v in strings):
   hits.append(dict(sheet=s.title,row=n,LAMC3_cells=';'.join(f'{rowcells[i].coordinate}:{v}' for i,v in enumerate(strings) if re.search(r'\bLAMC3\b',v,re.I)),row_contains_NPM1=any(re.search(r'\bNPM1\b',v,re.I) for v in strings),row_values=json.dumps(vals,default=str,ensure_ascii=False)))
 sheetcounts.append(dict(sheet=s.title,rows_scanned=n,max_column=s.max_column))
for name,rows,fields in [('Polonen_LAMC3_hits.tsv',hits,['sheet','row','LAMC3_cells','row_contains_NPM1','row_values']),('Polonen_sheet_scope.tsv',sheetcounts,['sheet','rows_scanned','max_column'])]:
 with (P/'tables'/name).open('w',encoding='utf-8',newline='') as f:
  z=csv.DictWriter(f,fieldnames=fields,delimiter='\t');z.writeheader();z.writerows(rows)
row('Polonen2024 public Supplementary Tables workbook','LAMC3 whole-word across all cells; NPM1 co-occurrence reviewed separately',f'{len(sheetcounts)} sheets / {sum(x["rows_scanned"] for x in sheetcounts)} rows',json.dumps(hits,default=str),str(M/'Polonen2024_supplement.xlsx'),'https://www.nature.com/articles/s41586-024-07807-0')
terms=['(NPM1[All Fields] OR NPM[All Fields] OR nucleophosmin[All Fields] OR B23[All Fields]) AND (LAMC3[All Fields] OR "laminin gamma 3"[All Fields])','"NPM1-LAMC3"[All Fields] OR "LAMC3-NPM1"[All Fields] OR "NPM1::LAMC3"[All Fields] OR "LAMC3::NPM1"[All Fields]','LAMC3[All Fields] AND (fusion[All Fields] OR rearrangement[All Fields])']
for i,term in enumerate(terms):
 url='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?'+urllib.parse.urlencode(dict(db='pubmed',term=term,retmode='json',retmax=100))
 try:
  b=urllib.request.urlopen(url,timeout=40).read();(M/f'PubMed_query_{i+1}.json').write_bytes(b);d=json.loads(b);result=json.dumps(d['esearchresult'])
 except Exception as e:result='access_failed: '+str(e)
 row('PubMed ESearch',term,'Indexed bibliographic fields; not exhaustive unpublished fusion catalogs',result,f'metadata/PubMed_query_{i+1}.json',url)
row('Yuen Haematologica supplementary table3','LAMC3','All6 sheets; one LAMC3 row','AML_9; NUP98 exon13 NM_016320; LAMC3 exon24 NM_006059.4; chr9:133957548,chr11:3756455. Main article table labels NUP98::LAMC3 as AML_10: preserve case-ID/coordinate semantics discrepancy; no exact protein reconstruction.','metadata/Yuen_supplement.xlsx','https://haematologica.org/article/view/12220/79353')
with (P/'tables/novelty_search_log.tsv').open('w',encoding='utf-8',newline='') as f:
 z=csv.DictWriter(f,fieldnames=list(out[0]),delimiter='\t');z.writeheader();z.writerows(out)
print('Mitelman pairs',len(pairs),'target',exact,'relevant',matches);print('Polonen LAMC3 rows',len(hits));print('PubMed',[r['result'][:150] for r in out if r['source']=='PubMed ESearch'])
