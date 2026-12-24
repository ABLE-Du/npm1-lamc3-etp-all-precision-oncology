# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Source-locked comparison of identical LAMC3 tails in three AF3 contexts."""
from pathlib import Path
import csv,json,hashlib,math,itertools,datetime,sys,platform,shutil
import numpy as np
import scipy,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from Bio import __version__ as bio_version
P=Path(__file__).resolve().parent; A=P.parent; R=A.parents[2]
V=R/'phase3_mechanism/03_structures_alternative_v5/afserver_monomers_3seed_20261123'
protocol=json.loads((P/'FROZEN_TAIL_COMPARISON_PROTOCOL.json').read_text())
contexts=['isolated_tail','fusion_monomer','WT4_fusion']; colors=['#0072B2','#D55E00','#009E73']
labels={'isolated_tail':'Isolated tail316','fusion_monomer':'Fusion539 monomer','WT4_fusion':'WT4 + fusion539'}
domains={f'domain_{i+1}':tuple(x) for i,x in enumerate(protocol['domains_tail_1based'])}
sources={}; models=[]; residues=[]; regions=[]; crosses=[]; blockrows=[]; task_inputs=[]
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source(p):sources[str(p)]=sha(p)
def readj(p):source(p);return json.loads(Path(p).read_text())
def rows(p):
 with Path(p).open(newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def tsv(name,data):
 assert data,name
 with (P/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]),delimiter='\t');w.writeheader();w.writerows(data)
def jsonout(name,x):(P/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def stats(x):
 x=np.asarray(x);return {'mean':float(x.mean()),'median':float(np.median(x)),'p90':float(np.quantile(x,.9)),'min':float(x.min()),'max':float(x.max())}
def offdiag(m):return m[~np.eye(len(m),dtype=bool)]
def tailarray(z,idx):return np.asarray(z)[idx]
def describe(m,pae,tokenchain,tokenres,tailidx):
 q=m['ca']; xyz=m['xyz']; assert q.shape==(316,) and xyz.shape==(316,3)
 assert np.isfinite(q).all() and q.min()>=0 and q.max()<=100
 tidx=np.asarray(tailidx);m['tail_pae']=pae[np.ix_(tidx,tidx)].copy()
 for i in range(316):
  residues.append({'context':m['context'],'task':m['task'],'seed':m['seed'],'sample':m['sample'],'chain':m['chain'],'tail_residue_1based':i+1,'fusion_residue_1based':i+224,'native_LAMC3_residue_1based':i+1260,'aa':m['sequence'][i],'source_chain_residue_1based':int(tokenres[tidx[i]]),'token_index_0based':int(tidx[i]),'CA_pLDDT_0_100':float(q[i]),'mean_present_atom_pLDDT_0_100':float(m['atom_mean'][i]),'mean_PAE_row_residue_column_other_tail_A':float(np.delete(m['tail_pae'][i],i).mean())})
 for region,(start,end) in protocol['regions_tail_1based'].items():
  ix=np.arange(start-1,end);sub=m['tail_pae'][np.ix_(ix,ix)];stat=stats(offdiag(sub));m.setdefault('domain_p90',{})[region]=stat['p90']
  regions.append({'context':m['context'],'task':m['task'],'seed':m['seed'],'sample':m['sample'],'region':region,'start_tail':start,'end_tail':end,'n_residues':len(ix),'mean_CA_pLDDT':float(q[ix].mean()),'min_CA_pLDDT':float(q[ix].min()),'fraction_CA_ge70':float(np.mean(q[ix]>=70)),'fraction_CA_ge80':float(np.mean(q[ix]>=80)),'mean_atom_pLDDT':float(m['atom_mean'][ix].mean()),'PAE_offdiagonal_mean_A':stat['mean'],'PAE_offdiagonal_median_A':stat['median'],'PAE_offdiagonal_p90_A':stat['p90']})
 for dn,(s,e) in domains.items():
  for dn2,(s2,e2) in domains.items():
   mat=m['tail_pae'][s-1:e,s2-1:e2];values=offdiag(mat) if dn==dn2 else mat.ravel()
   blockrows.append({'context':m['context'],'task':m['task'],'seed':m['seed'],'sample':m['sample'],'row_region':dn,'column_region':dn2,'PAE_mean_A':float(values.mean()),'PAE_p90_A':float(np.quantile(values,.9)),'diagonal_excluded':dn==dn2})
 if m['context']=='isolated_tail':
  crosses.append({'context':m['context'],'task':m['task'],'seed':m['seed'],'sample':m['sample'],'other_chain':'NA','other_region':'NPM1_not_present','row_region':'NA','column_region':'NA','PAE_mean_A':'NA','PAE_median_A':'NA','PAE_p90_A':'NA','status':'not_applicable'})
 else:
  for ch in dict.fromkeys(tokenchain):
   for region,start,end in [('NPM1_1_223',1,223),('NPM1_core_1_117',1,117)]:
    ix=np.where((tokenchain==ch)&(tokenres>=start)&(tokenres<=end))[0]
    assert len(ix)==end-start+1
    for rowidx,colidx,rowname,colname in [(tidx,ix,'tail',region),(ix,tidx,region,'tail')]:
     b=pae[np.ix_(rowidx,colidx)];st=stats(b)
     crosses.append({'context':m['context'],'task':m['task'],'seed':m['seed'],'sample':m['sample'],'other_chain':ch,'other_region':region,'row_region':rowname,'column_region':colname,'PAE_mean_A':st['mean'],'PAE_median_A':st['median'],'PAE_p90_A':st['p90'],'status':'same_fusion_chain' if ch==m['chain'] else 'other_WT_chain'})
 m['model_id']=m['task']+'_sample'+str(m['sample']);models.append(m)

print('START',utc(),flush=True)
source(P/'FROZEN_TAIL_COMPARISON_PROTOCOL.json')
intake=readj(A/'intake/intake_status.json');assert len(intake['results'])==12
assert all(x['status']=='TECHNICAL_MAPPING_PASS' for x in intake['results'])
selected=[x for x in intake['results'] if x['group'] in ['TAIL316','WT4_FUSION1']];assert len(selected)==6
(P/'intake_status_input_snapshot.json').write_text(json.dumps(intake,ensure_ascii=False,indent=2)+'\n')
expected=readj(A/'input_sequence_audit.json');assert expected['status']=='PASS'
msa_audit=readj(A/'method_audit/AUDIT_RESULT.json');assert msa_audit['request_all_templates_false'] and not msa_audit['custom_msa_or_templates_present']
for j in selected:
 ctx={'TAIL316':'isolated_tail','WT4_FUSION1':'WT4_fusion'}[j['group']];seeds=j['actual_seeds'];assert len(seeds)==1
 seed=str(seeds[0]);task=f'{ctx}_seed{seed}';dest=A/'intake'/j['sha256'][:16]
 source(dest/'acceptance.json');assert len(j['models'])==5
 req=j['job_request'];ent=req['sequences'];assert all(x['proteinChain'].get('useStructureTemplate') is False for x in ent)
 task_inputs.append({'context':ctx,'task':task,'actual_seed':seed,'samples':5,'ZIP':j['zip'],'ZIP_sha256':j['sha256'],'request_name':req['name'],'template':False,'MSA':'server managed; actual returned MSA audit separate','source':'v6_intake'})
 for model in j['models']:
  k=model['sample'];matches=[(ch,seq) for ch,seq in model['chain_sequences'].items() if len(seq)==(316 if ctx=='isolated_tail' else 539)];assert len(matches)==1
  ch,seq=matches[0];tailseq=seq if ctx=='isolated_tail' else seq[223:]
  assert hashlib.sha256(tailseq.encode()).hexdigest()==protocol['tail_sequence_sha256']
  if ctx!='isolated_tail':assert hashlib.sha256(seq.encode()).hexdigest()==protocol['fusion_sequence_sha256']
  npz=dest/f'sample_{k}_normalized.npz';mp=dest/f'sample_{k}_atom_residue_token_map.tsv';source(npz);source(mp)
  z=np.load(npz);tc=z['token_chain_ids'];tr=z['token_res_ids'];idx=np.where((tc==ch)&(tr>=(1 if ctx=='isolated_tail' else 224)))[0];assert len(idx)==316
  amap=rows(mp);sumq=np.zeros(len(tc));cnt=np.zeros(len(tc),dtype=int)
  for a in amap:t=int(a['token_index_0based']);sumq[t]+=float(a['atom_plddt_0_100']);cnt[t]+=1
  assert (cnt>0).all()
  m={'context':ctx,'task':task,'seed':seed,'sample':k,'chain':ch,'sequence':tailseq,'xyz':z['ca_xyz'][idx].copy(),'ca':z['ca_plddt_0_100'][idx].copy(),'atom_mean':(sumq/cnt)[idx],'source_npz':str(npz)}
  describe(m,z['pae'],tc,tr,idx)
 print('LOADED',task,flush=True)
old=readj(V/'input_acceptance_manifest.json');old=[j for j in old if j['name']=='NPM1_LAMC3_539'];assert len(old)==3
source(V/'residue_confidence.tsv');oldconf={(r['construct'],int(r['sample']),int(r['residue_1based'])):r for r in rows(V/'residue_confidence.tsv') if r['construct'].startswith('fusion_')}
for j in old:
 assert j['sequence_sha256']==protocol['fusion_sequence_sha256'];seed=str(j['actual_seed'][0]);task=j['construct'];assert len(j['models'])==5
 task_inputs.append({'context':'fusion_monomer','task':task,'actual_seed':seed,'samples':5,'ZIP':str(V.parent/'raw_results'/j['zip']),'ZIP_sha256':j['zip_sha256'],'request_name':j['job_name'],'template':j['template'],'MSA':'server managed; actual returned MSA audit separate','source':'v5_accepted_monomer'})
 for model in j['models']:
  k=model['sample'];p=V/f'{task}_sample_{k}.npz';source(p);z=np.load(p);assert z['ca_xyz'].shape==(539,3)
  mapfile=V/f'{task}_sample_{k}_atom_mapping.tsv';source(mapfile);amap=rows(mapfile);chainset={x['chain'] for x in amap};assert len(chainset)==1;oldchain=next(iter(chainset))
  conf=[oldconf[(task,k,i)] for i in range(224,540)];seq=''.join(x['aa'] for x in conf);assert hashlib.sha256(seq.encode()).hexdigest()==protocol['tail_sequence_sha256']
  m={'context':'fusion_monomer','task':task,'seed':seed,'sample':k,'chain':oldchain,'sequence':seq,'xyz':z['ca_xyz'][223:].copy(),'ca':z['plddt'][223:].copy(),'atom_mean':np.array([float(x['mean_atom_plddt_0_100']) for x in conf]),'source_npz':str(p)}
  assert np.allclose(m['ca'],[float(x['ca_plddt_0_100']) for x in conf],atol=1e-12)
  describe(m,z['pae'],np.array([oldchain]*539),np.arange(1,540),np.arange(223,539))
 print('LOADED',task,flush=True)
assert len(models)==45 and all(sum(m['context']==c for m in models)==15 for c in contexts)
models.sort(key=lambda m:(contexts.index(m['context']),m['task'],m['sample']))
tsv('task_input_sequence_manifest.tsv',task_inputs);tsv('residue_confidence_and_mapping.tsv',residues);tsv('region_model_metrics.tsv',regions);tsv('cross_NPM1_PAE_model_metrics.tsv',crosses);tsv('local_domain_PAE_blocks.tsv',blockrows)

def fit(x,y):
 a=x.mean(0);b=y.mean(0);u,s,vh=np.linalg.svd((x-a).T@(y-b));rot=u@np.diag([1,1,np.linalg.det(u@vh)])@vh
 return rot,a,b,float(np.sqrt(np.mean(np.sum(((x-a)@rot-(y-b))**2,axis=1))))
pairrows=[]
for left,right in itertools.combinations(models,2):
 for dn,(start,end) in domains.items():
  ix=np.arange(start-1,end);mask=(left['ca'][ix]>=70)&(right['ca'][ix]>=70);kept=ix[mask];need=max(8,math.ceil(.8*len(ix)));rmsd=None;dRMSD=None
  if len(kept)>=need:
   rmsd=fit(left['xyz'][kept],right['xyz'][kept])[3]
   da=np.linalg.norm(left['xyz'][kept,None]-left['xyz'][None,kept],axis=2);db=np.linalg.norm(right['xyz'][kept,None]-right['xyz'][None,kept],axis=2);dRMSD=float(np.sqrt(np.mean((offdiag(da-db))**2)))
  all_rmsd=fit(left['xyz'][ix],right['xyz'][ix])[3];confidence_ok=len(kept)>=need and left['domain_p90'][dn]<=5 and right['domain_p90'][dn]<=5
  pairrows.append({'left_context':left['context'],'left_task':left['task'],'left_seed':left['seed'],'left_sample':left['sample'],'right_context':right['context'],'right_task':right['task'],'right_seed':right['seed'],'right_sample':right['sample'],'domain':dn,'tail_start':start,'tail_end':end,'domain_n':len(ix),'n_CA_both_ge70':len(kept),'minimum_n':need,'coverage_pass':len(kept)>=need,'left_PAE_p90_A':left['domain_p90'][dn],'right_PAE_p90_A':right['domain_p90'][dn],'supported_primary':confidence_ok,'local_RMSD_masked_A':rmsd if rmsd is not None else 'NA','local_dRMSD_masked_A':dRMSD if dRMSD is not None else 'NA','local_RMSD_all_residues_A':all_rmsd,'scope':'within_task' if left['task']==right['task'] else ('within_context_cross_tasks' if left['context']==right['context'] else 'between_contexts')})
assert len(pairrows)==2970
tsv('all_local_model_pair_comparisons.tsv',pairrows)
summ=[]
keyfn=lambda r:(r['left_context'],r['right_context'],r['left_task'],r['right_task'],r['domain'],r['scope'])
for key,gg in itertools.groupby(sorted(pairrows,key=keyfn),keyfn):
 g=list(gg);valid=[x['local_RMSD_masked_A'] for x in g if x['local_RMSD_masked_A']!='NA'];supp=[x['local_RMSD_masked_A'] for x in g if x['supported_primary']]
 row=dict(zip(['left_context','right_context','left_task','right_task','domain','scope'],key));row.update(n_model_pairs=len(g),n_coverage_pass=len(valid),n_supported_primary=len(supp),min_n_CA=min(x['n_CA_both_ge70'] for x in g),max_n_CA=max(x['n_CA_both_ge70'] for x in g),median_masked_RMSD_A=float(np.median(valid)) if valid else 'NA',min_masked_RMSD_A=float(min(valid)) if valid else 'NA',max_masked_RMSD_A=float(max(valid)) if valid else 'NA',median_supported_RMSD_A=float(np.median(supp)) if supp else 'NA',median_all_residue_RMSD_A=float(np.median([x['local_RMSD_all_residues_A'] for x in g])))
 summ.append(row)
tsv('task_pair_local_stability.tsv',summ)
taskstats=[]
for key,gg in itertools.groupby(sorted(regions,key=lambda r:(r['context'],r['task'],r['region'])),lambda r:(r['context'],r['task'],r['region'])):
 g=list(gg);q={'context':key[0],'task':key[1],'actual_seed':g[0]['seed'],'region':key[2],'n_samples':len(g)}
 for metric in ['mean_CA_pLDDT','min_CA_pLDDT','fraction_CA_ge70','mean_atom_pLDDT','PAE_offdiagonal_mean_A','PAE_offdiagonal_p90_A']:
  vals=[x[metric] for x in g]
  for st,val in [('mean',np.mean(vals)),('median',np.median(vals)),('min',min(vals)),('max',max(vals))]:q[metric+'_'+st]=float(val)
 taskstats.append(q)
tsv('task_region_summary.tsv',taskstats)
crosssum=[]
for key,gg in itertools.groupby(sorted(crosses,key=lambda r:(r['context'],r['task'],r['status'],r['other_chain'],r['other_region'],r['row_region'],r['column_region'])),lambda r:(r['context'],r['task'],r['status'],r['other_chain'],r['other_region'],r['row_region'],r['column_region'])):
 g=list(gg);q=dict(zip(['context','task','status','other_chain','other_region','row_region','column_region'],key));q['actual_seed']=g[0]['seed'];q['n_samples']=len(g)
 for st,func in [('median',np.median),('min',min),('max',max)]:q['PAE_block_mean_'+st+'_A']=float(func([x['PAE_mean_A'] for x in g])) if key[2]!='not_applicable' else 'NA'
 crosssum.append(q)
tsv('task_cross_NPM1_PAE_summary.tsv',crosssum)

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
def savefig(name,fig):
 for ext in ['png','pdf','svg']:fig.savefig(P/f'{name}.{ext}',dpi=220,bbox_inches='tight')
 plt.close(fig)
fig,axs=plt.subplots(3,1,figsize=(10,8),sharex=True,sharey=True)
for ax,ctx,color in zip(axs,contexts,colors):
 for task in sorted(set(m['task'] for m in models if m['context']==ctx)):
  group=[m for m in models if m['task']==task];scores=np.array([m['ca'] for m in group]);ax.plot(np.arange(1,317),scores.mean(0),label='seed '+group[0]['seed'],lw=1)
  ax.fill_between(np.arange(1,317),scores.min(0),scores.max(0),alpha=.06)
 for dn,(s,e) in domains.items():ax.axvspan(s,e,color='grey',alpha=.12)
 ax.axhline(70,color='grey',ls='--',lw=.6);ax.set_ylim(0,100);ax.set_ylabel('CA pLDDT (0–100)');ax.set_title(labels[ctx]);ax.legend(ncol=3,fontsize=8)
axs[-1].set_xlabel('Tail residue (native LAMC3 = position +1259; fusion = position +223)');fig.suptitle('Lines: task mean of 5 samples; faint bands: within-task sample range',y=1.005);fig.tight_layout();savefig('tail_confidence_by_task',fig)
fig,axs=plt.subplots(3,3,figsize=(10,10),sharex=True,sharey=True)
for i,ctx in enumerate(contexts):
 for j,task in enumerate(sorted(set(m['task'] for m in models if m['context']==ctx))):
  group=[m for m in models if m['task']==task];mat=np.mean([m['tail_pae'] for m in group],axis=0);np.save(P/f'{task}_mean_tail_PAE.npy',mat)
  im=axs[i,j].imshow(mat,origin='lower',vmin=0,vmax=31.75,cmap='viridis',extent=[.5,316.5,.5,316.5]);axs[i,j].set_title(labels[ctx]+'\nseed '+group[0]['seed'],fontsize=9)
  if j==0:axs[i,j].set_ylabel('PAE row: tail residue')
  if i==2:axs[i,j].set_xlabel('PAE column: tail residue')
fig.subplots_adjust(right=.88,hspace=.28);cb=fig.add_axes([.90,.15,.02,.7]);fig.colorbar(im,cax=cb,label='Mean token PAE (Å); all 5 samples');savefig('tail_PAE_all_tasks',fig)
comparisons=[('isolated_tail','fusion_monomer'),('isolated_tail','WT4_fusion'),('fusion_monomer','WT4_fusion')]
fig,axs=plt.subplots(3,3,figsize=(11,9))
for i,(lc,rc) in enumerate(comparisons):
 lt=sorted(set(m['task'] for m in models if m['context']==lc));rt=sorted(set(m['task'] for m in models if m['context']==rc))
 for j,dn in enumerate(domains):
  mat=np.full((3,3),np.nan);counts=np.zeros((3,3),int)
  for row in summ:
   if (row['left_context'],row['right_context'],row['domain'])==(lc,rc,dn):
    a=lt.index(row['left_task']);b=rt.index(row['right_task']);mat[a,b]=row['median_masked_RMSD_A'] if row['median_masked_RMSD_A']!='NA' else np.nan;counts[a,b]=row['n_supported_primary']
  im=axs[i,j].imshow(mat,vmin=0,vmax=3,cmap='magma_r');axs[i,j].set_xticks(range(3),['task1','task2','task3']);axs[i,j].set_yticks(range(3),['task1','task2','task3']);axs[i,j].set_title(dn+' tail '+str(domains[dn]))
  for a in range(3):
   for b in range(3):axs[i,j].text(b,a,f'{mat[a,b]:.2f} Å\n{counts[a,b]}/25',ha='center',va='center',fontsize=8,color='black' if np.nan_to_num(mat[a,b])<1.4 else 'white')
  axs[i,j].set_xlabel(labels[rc]);axs[i,j].set_ylabel(labels[lc])
fig.suptitle('Local RMSD: task-pair medians of 25 model pairs; counts = PAE-supported pairs',y=1.005);fig.tight_layout();savefig('tail_local_task_pair_RMSD',fig)
fig=plt.figure(figsize=(12,4));ref=next(m for m in models if m['task']=='fusion_1' and m['sample']==0)
for j,(dn,(start,end)) in enumerate(domains.items()):
 ax=fig.add_subplot(1,3,j+1,projection='3d');ix=np.arange(start-1,end)
 for ctx,col in zip(contexts,colors):
  for m in [x for x in models if x['context']==ctx]:
   kept=ix[(m['ca'][ix]>=70)&(ref['ca'][ix]>=70)]
   if len(kept)<max(8,math.ceil(.8*len(ix))):continue
   rot,a,b,_=fit(m['xyz'][kept],ref['xyz'][kept]);z=(m['xyz'][ix]-a)@rot+b;ax.plot(*z.T,color=col,alpha=.22,lw=.7)
  ax.plot([],[],[],color=col,label=labels[ctx])
 ax.set_title(f'{dn}: tail {start}–{end}');ax.set_xlabel('X Å');ax.set_ylabel('Y Å');ax.set_zlabel('Z Å');ax.set_box_aspect((1,1,1))
 if j==0:ax.legend(fontsize=7,loc='upper left')
fig.suptitle('Each local domain independently aligned; no inter-domain or whole-tail pose inference',y=1.01);fig.tight_layout();savefig('tail_local_overlays',fig)

contextsummary=[]
for ctx in contexts:
 rr=[x for x in regions if x['context']==ctx and x['region']=='full_tail'];tt=[x for x in taskstats if x['context']==ctx and x['region']=='full_tail']
 contextsummary.append({'context':ctx,'n_tasks':3,'n_models':15,'model_mean_CA_pLDDT_min':min(x['mean_CA_pLDDT'] for x in rr),'model_mean_CA_pLDDT_max':max(x['mean_CA_pLDDT'] for x in rr),'task_median_CA_pLDDT_min':min(x['mean_CA_pLDDT_median'] for x in tt),'task_median_CA_pLDDT_max':max(x['mean_CA_pLDDT_median'] for x in tt),'model_tail_PAE_mean_min':min(x['PAE_offdiagonal_mean_A'] for x in rr),'model_tail_PAE_mean_max':max(x['PAE_offdiagonal_mean_A'] for x in rr)})
tsv('context_summary.tsv',contextsummary)
comp=[]
for lc,rc in comparisons:
 for dn in domains:
  g=[x for x in summ if (x['left_context'],x['right_context'],x['domain'])==(lc,rc,dn)];assert len(g)==9
  valid=[x['median_masked_RMSD_A'] for x in g if x['median_masked_RMSD_A']!='NA'];comp.append({'left_context':lc,'right_context':rc,'domain':dn,'task_pairs':9,'model_pairs':sum(x['n_model_pairs'] for x in g),'supported_pairs':sum(x['n_supported_primary'] for x in g),'task_median_RMSD_min_A':min(valid) if valid else 'NA','task_median_RMSD_max_A':max(valid) if valid else 'NA','model_pair_RMSD_min_A':min(x['min_masked_RMSD_A'] for x in g if x['min_masked_RMSD_A']!='NA') if valid else 'NA','model_pair_RMSD_max_A':max(x['max_masked_RMSD_A'] for x in g if x['max_masked_RMSD_A']!='NA') if valid else 'NA'})
tsv('comparison_summary.tsv',comp)
cross_range=[]
for ctx in ['fusion_monomer','WT4_fusion']:
 for rowreg,colreg in [('tail','NPM1_1_223'),('NPM1_1_223','tail')]:
  g=[x for x in crosses if x['context']==ctx and x['status']=='same_fusion_chain' and x['row_region']==rowreg and x['column_region']==colreg];assert len(g)==15
  cross_range.append({'context':ctx,'row':rowreg,'column':colreg,'min':min(x['PAE_mean_A'] for x in g),'max':max(x['PAE_mean_A'] for x in g)})
jsonout('environment.json',{'utc':utc(),'python':sys.version,'executable':sys.executable,'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,'biopython':bio_version,'platform':platform.platform(),'GPU_used':False})
jsonout('input_hashes.json',sources)
jsonout('FINAL_ACCEPTANCE.json',{'utc':utc(),'status':'COMPLETED_LOCAL_TAIL_COMPARISON','models':45,'contexts':3,'tasks':9,'residues':len(residues),'all_tail_sequence_hashes_equal':True,'all_local_pair_domain_rows':len(pairrows),'between_context_comparison_summary':comp,'same_fusion_cross_PAE':cross_range,'protocol_sha256':sha(P/'FROZEN_TAIL_COMPARISON_PROTOCOL.json'),'all_sources_unchanged':all(sha(p)==h for p,h in sources.items()),'source_server_exit_codes':'not applicable; no fabricated server exit','local_script_finished':True,'biological_replication':False})
lines=['# LAMC3[deidentified_zh_text]','',f'[deidentified_zh_text]：{utc()}。【[deidentified_zh_text]】3[deidentified_zh_text]316 aa[deidentified_zh_text]、[deidentified_zh_text]3[deidentified_zh_text]539 aa[deidentified_zh_text]3[deidentified_zh_text]WT4+fusion[deidentified_zh_text]，[deidentified_zh_text]45[deidentified_zh_text]。[deidentified_zh_text]3[deidentified_zh_text]，[deidentified_zh_text]5[deidentified_zh_text]。[deidentified_zh_text]ZIP[deidentified_zh_text]intake[deidentified_zh_text]。','', '## [deidentified_zh_text]','', '| [deidentified_zh_text] | 15[deidentified_zh_text]CA pLDDT[deidentified_zh_text] | 3[deidentified_zh_text] | [deidentified_zh_text]PAE[deidentified_zh_text] Å |','|---|---:|---:|---:|']
for x in contextsummary:lines.append(f"| {labels[x['context']]} | {x['model_mean_CA_pLDDT_min']:.2f}–{x['model_mean_CA_pLDDT_max']:.2f} | {x['task_median_CA_pLDDT_min']:.2f}–{x['task_median_CA_pLDDT_max']:.2f} | {x['model_tail_PAE_mean_min']:.2f}–{x['model_tail_PAE_mean_max']:.2f} |")
lines+=['','【[deidentified_zh_text]】[deidentified_zh_text]316 aa[deidentified_zh_text]SHA256 `'+protocol['tail_sequence_sha256']+'`。[deidentified_zh_text]t[deidentified_zh_text]223+t、[deidentified_zh_text]LAMC31259+t；[deidentified_zh_text]N[deidentified_zh_text]。[deidentified_zh_text]task_input_sequence_manifest.tsv。[deidentified_zh_text]method_audit[deidentified_zh_text]21 ZIP[deidentified_zh_text]54 A3M：[deidentified_zh_text]paired/unpaired[deidentified_zh_text]；[deidentified_zh_text]3[deidentified_zh_text]。[deidentified_zh_text]，[deidentified_zh_text]MSA。[deidentified_zh_text]MSA[deidentified_zh_text]，[deidentified_zh_text]/[deidentified_zh_text]，[deidentified_zh_text]query[deidentified_zh_text]。','','| [deidentified_zh_text] | [deidentified_zh_text] | 9[deidentified_zh_text]RMSD[deidentified_zh_text] Å | [deidentified_zh_text]PAE/[deidentified_zh_text] |','|---|---|---:|---:|']
for x in comp:
 vals=f"{x['task_median_RMSD_min_A']:.3f}–{x['task_median_RMSD_max_A']:.3f}" if x['task_median_RMSD_min_A']!='NA' else 'NA'
 lines.append(f"| {labels[x['left_context']]} vs {labels[x['right_context']]} | {x['domain']} {domains[x['domain']]} | {vals} | {x['supported_pairs']}/{x['model_pairs']} |")
lines+=['','【[deidentified_zh_text]】RMSD[deidentified_zh_text]；[deidentified_zh_text]25[deidentified_zh_text]，[deidentified_zh_text]。[deidentified_zh_text]、[deidentified_zh_text]、[deidentified_zh_text]、[deidentified_zh_text]dRMSD[deidentified_zh_text]；[deidentified_zh_text]。[deidentified_zh_text]。','','[deidentified_zh_text]NPM1[deidentified_zh_text]PAE（[deidentified_zh_text]/[deidentified_zh_text]，[deidentified_zh_text]）：']
for x in cross_range:lines.append(f"- {labels[x['context']]}：row={x['row']}，column={x['column']}，15[deidentified_zh_text]{x['min']:.2f}–{x['max']:.2f} Å。")
lines+=['','[deidentified_zh_text]NPM1[deidentified_zh_text]，[deidentified_zh_text]PAE[deidentified_zh_text]0。[deidentified_zh_text]4[deidentified_zh_text]WT[deidentified_zh_text]，[deidentified_zh_text]PAE[deidentified_zh_text]。[deidentified_zh_text]/[deidentified_zh_text]PAE[deidentified_zh_text]local_domain_PAE_blocks.tsv，[deidentified_zh_text]task_cross_NPM1_PAE_summary.tsv。','','## [deidentified_zh_text]','', '【[deidentified_zh_text]】[deidentified_zh_text]v6[deidentified_zh_text]：[deidentified_zh_text]110–124、128–140、288–309（[deidentified_zh_text]333–347、351–363、511–532）。[deidentified_zh_text]v5[deidentified_zh_text]15[deidentified_zh_text]，[deidentified_zh_text]。[deidentified_zh_text]。[deidentified_zh_text]Kabsch[deidentified_zh_text]CA pLDDT≥70[deidentified_zh_text]max(8,ceil(80%[deidentified_zh_text]))[deidentified_zh_text]；[deidentified_zh_text]PAE p90≤5 Å[deidentified_zh_text]。[deidentified_zh_text]。','', 'AF3[deidentified_zh_text]pLDDT[deidentified_zh_text]0–100[deidentified_zh_text]；[deidentified_zh_text]CA[deidentified_zh_text]，[deidentified_zh_text]。[deidentified_zh_text]，[deidentified_zh_text]100。PAE[deidentified_zh_text]token[deidentified_zh_text]。[deidentified_zh_text]intake[deidentified_zh_text]mmCIF B[deidentified_zh_text]，[deidentified_zh_text]；[deidentified_zh_text]45[deidentified_zh_text]token[deidentified_zh_text]。','', '【[deidentified_zh_text]】[deidentified_zh_text]/[deidentified_zh_text]、[deidentified_zh_text]PAE[deidentified_zh_text]，[deidentified_zh_text]、[deidentified_zh_text]、[deidentified_zh_text]ETP。[deidentified_zh_text]316 aa[deidentified_zh_text]；[deidentified_zh_text]1575 aa LAMC3。[deidentified_zh_text]。[deidentified_zh_text]；[deidentified_zh_text]。','', '## [deidentified_zh_text]','', '- `FROZEN_TAIL_COMPARISON_PROTOCOL.json`、`input_hashes.json`、`environment.json`、[deidentified_zh_text]jobctl[deidentified_zh_text]。','- `residue_confidence_and_mapping.tsv`、`region_model_metrics.tsv`、`task_region_summary.tsv`。','- `all_local_model_pair_comparisons.tsv`、`task_pair_local_stability.tsv`、`comparison_summary.tsv`。','- `local_domain_PAE_blocks.tsv`、`cross_NPM1_PAE_model_metrics.tsv`[deidentified_zh_text]。','- [deidentified_zh_text]：`tail_confidence_by_task`、`tail_PAE_all_tasks`、`tail_local_task_pair_RMSD`、`tail_local_overlays`，[deidentified_zh_text]PNG/PDF/SVG。','', '[deidentified_zh_text]，[deidentified_zh_text]v6[deidentified_zh_text]/[deidentified_zh_text]。[deidentified_zh_text]ZIP[deidentified_zh_text]intake[deidentified_zh_text]，[deidentified_zh_text]。']
(P/'TAIL_COMPARISON_CN.md').write_text('\n'.join(lines)+'\n')
manifest=[{'path':str(p.relative_to(P)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(P.rglob('*')) if p.is_file() and p.name!='OUTPUT_MANIFEST.tsv'];tsv('OUTPUT_MANIFEST.tsv',manifest)
print('DONE',utc(),len(models),len(pairrows),flush=True)
