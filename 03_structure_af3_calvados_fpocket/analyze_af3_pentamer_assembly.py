# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""CPU-only AF3 five-chain comparison; frozen protocol in PROTOCOL_CN.md.
All coordinates/distances Angstrom. Model samples are computational sampling.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json, hashlib, itertools, datetime, sys, platform
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from Bio.PDB import PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
CORE=np.array([r for r in range(15,118) if r not in (35,36,37,38)])
PERMS=np.array(list(itertools.permutations(range(5))))
GROUPS=['WT5','WT4_TRUNC1','WT4_FUSION1']
COLORS={'WT5':'#377eb8','WT4_TRUNC1':'#ff7f00','WT4_FUSION1':'#984ea3'}
sources={}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def source(p):
    p=Path(p); sources[str(p)]=sha(p); return p

def savej(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def table(name, rows):
    x=pd.DataFrame(rows); x.to_csv(OUT/name,sep='\t',index=False); return x

def fit(moving,reference,perms=PERMS):
    # Row-vector Kabsch, correcting improper rotations. Candidate chain maps
    # each fixed reference slot to a moving chain; no biological chain identity.
    p=moving[perms].reshape(len(perms),-1,3).astype(float)
    q=reference.reshape(-1,3).astype(float)
    pm=p.mean(1,keepdims=True); qm=q.mean(0)
    pc=p-pm; qc=q-qm
    u,s,vt=np.linalg.svd(np.einsum('pni,nj->pij',pc,qc))
    d=np.ones((len(perms),3)); d[:,-1]=np.linalg.det(u@vt)
    rot=(u*d[:,None,:])@vt
    aligned=pc@rot+qm
    rms=np.sqrt(np.mean(np.sum((aligned-q)**2,axis=2),axis=1))
    order=np.argsort(rms); k=int(order[0]); perm=perms[k]
    return dict(rms=float(rms[k]),second=float(rms[order[1]]) if len(order)>1 else None,
                perm=perm,rot=rot[k],center=pm[k,0],refcenter=qm,
                aligned=aligned[k].reshape(reference.shape),all_rms=rms)

def local_rms(a,b):
    a=a-a.mean(0);b=b-b.mean(0);u,s,vt=np.linalg.svd(a.T@b)
    d=np.ones(3);d[-1]=np.linalg.det(u@vt);r=(u*d)@vt
    return float(np.sqrt(np.mean(np.sum((a@r-b)**2,axis=1))))

def read_reference(name):
    p=source(ROOT/'reference_derived'/name)
    st=PDBParser(QUIET=True).get_structure(name,p)[0]
    chains=sorted(c.id for c in st)
    assert chains==list('ABCDE'),chains
    ca=np.array([[st[c][int(r)]['CA'].coord for r in CORE] for c in chains],float)
    xyz=[];keys=[]
    for c in chains:
        for r in st[c]:
            if r.id[1] not in CORE:continue
            for a in r:
                if a.element not in ('H','D'):
                    xyz.append(a.coord);keys.append((c,r.id[1]))
    xyz=np.array(xyz);pairs=cKDTree(xyz).query_pairs(5.,output_type='ndarray')
    contacts={t:set() for t in (4.,4.5,5.)}
    for (i,j),d in zip(pairs,np.linalg.norm(xyz[pairs[:,0]]-xyz[pairs[:,1]],axis=1)):
        a,b=keys[i],keys[j]
        if a[0]==b[0]:continue
        pair=tuple(sorted((a,b)))
        for t in contacts:
            if d<t:contacts[t].add(pair)
    return dict(ca=ca,contacts=contacts,chains=chains,path=p)

def contacts(xyz,tokens,atom_p,chain_ids,res_ids,n):
    pairs=cKDTree(xyz).query_pairs(5.,output_type='ndarray')
    ai,aj=pairs.T; dist=np.linalg.norm(xyz[ai]-xyz[aj],axis=1)
    ti,tj=tokens[ai],tokens[aj]
    valid=ti!=tj; ai=ai[valid];aj=aj[valid];dist=dist[valid];ti=ti[valid];tj=tj[valid]
    mats=[]
    for threshold in (0,70,80):
        m=np.full((n,n),np.inf,dtype=np.float32)
        ok=(atom_p[ai]>=threshold)&(atom_p[aj]>=threshold)
        np.minimum.at(m,(ti[ok],tj[ok]),dist[ok]);np.minimum.at(m,(tj[ok],ti[ok]),dist[ok])
        mats.append(m)
    cross=chain_ids[ti]!=chain_ids[tj]
    clash={}
    for threshold in (1.5,2.):
        ok=cross&(dist<threshold)
        clash[f'crosschain_atom_pairs_lt_{threshold}A']=int(ok.sum())
        clash[f'crosschain_residue_pairs_lt_{threshold}A']=len(set(zip(np.minimum(ti[ok],tj[ok]),np.maximum(ti[ok],tj[ok]))))
        clash[f'crosschain_atom_pairs_high70_lt_{threshold}A']=int((ok&(atom_p[ai]>=70)&(atom_p[aj]>=70)).sum())
    return mats,clash, (ai,aj,dist,ti,tj)

REGIONS={'core99':CORE,'retained_flexible118_223':np.arange(118,224),
         'NLS152_157':np.arange(152,158),'NLS191_197':np.arange(191,198),
         'acidic120_132':np.arange(120,133),'acidic161_188':np.arange(161,189),
         'breakpoint204_223':np.arange(204,224),'tail':np.arange(224,540),
         'tail_proximal224_243':np.arange(224,244)}

def main():
    savej(OUT/'RUNNING.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'python':sys.executable,'platform':platform.platform()})
    source(__file__);source(OUT/'PROTOCOL_CN.md');source(OUT/'PROTOCOL_FREEZE.json')
    intake=json.loads(source(ROOT/'intake'/'intake_status.json').read_text())
    audit=ROOT/'method_audit'/'AUDIT_RESULT.json'
    if audit.exists():source(audit)
    refs={k:read_reference(v) for k,v in {'2P1B':'2p1b_selected_pentamer.pdb','5EHD':'5ehd_pentamer.pdb'}.items()}
    ref=refs['2P1B']; same=fit(ref['ca'],ref['ca'])
    theta=.731;rotation=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1.]])
    transformed=(ref['ca']@rotation+np.array([18.,-42.,.913]))[[3,0,4,1,2]]
    rigid=fit(transformed,ref['ca']); cross=fit(refs['5EHD']['ca'],ref['ca'])
    assert same['rms']<1e-10 and rigid['rms']<1e-10
    assert abs(cross['rms']-.48548797089956436)<1e-5
    savej(OUT/'MATHEMATICAL_QC.json',{'status':'PASS_ENGINEERING_ONLY','same_structure_A':same['rms'],'rigid_rotation_translation_chain_permutation_A':rigid['rms'],'reference_5EHD_vs_2P1B_A':cross['rms'],'n_core_per_chain':99,'n_permutations':120,'predicted_models_in_engineering_test':0})
    rows=[];chainsrows=[];edgerows=[];regrows=[];confrows=[];sensitivity=[];clashrows=[];models=[];inputs=[];contactdetail=[];resconf=[]
    results=[x for x in intake['results'] if x.get('group') in GROUPS]
    assert len(results)==9
    for group in GROUPS:assert sum(x['group']==group for x in results)==3
    for job in results:
        group=job['group'];name=job['job_request']['name'];seed=','.join(job['actual_seeds']);idir=ROOT/'intake'/job['sha256'][:16]
        source(Path(job['zip']));source(idir/'acceptance.json')
        inputs.append({'group':group,'job':name,'seed':seed,'zip':job['zip'],'zip_sha256':job['sha256'],'sequence_lengths_and_copies':json.dumps([(len(s['proteinChain']['sequence']),s['proteinChain']['count']) for s in job['job_request']['sequences']]),'useStructureTemplate':json.dumps([s['proteinChain'].get('useStructureTemplate') for s in job['job_request']['sequences']]),'models':len(job['models'])})
        assert len(job['models'])==5
        for model in job['models']:
            sample=model['sample'];mid=f'{name}_sample{sample}';base={'group':group,'job':name,'seed':seed,'sample':sample,'model':mid}
            print('ANALYZE',mid,flush=True)
            npz=np.load(source(idir/f'sample_{sample}_normalized.npz'))
            ca=np.asarray(npz['ca_xyz'],float);cp=np.asarray(npz['ca_plddt_0_100'],float);pae=np.asarray(npz['pae'],float)
            tc=npz['token_chain_ids'].astype(str);tr=npz['token_res_ids'].astype(int);n=len(tc);chains=sorted(set(tc));assert len(chains)==5
            seqs=model['chain_sequences'];lens=sorted(map(len,seqs.values())); expected={'WT5':[294]*5,'WT4_TRUNC1':[223]+[294]*4,'WT4_FUSION1':[294]*4+[539]}[group];assert lens==expected
            target=[c for c in chains if len(seqs[c])!=294] if group!='WT5' else chains
            if group!='WT5':assert len(target)==1
            ix={(c,int(r)):i for i,(c,r) in enumerate(zip(tc,tr))}
            coreix=np.array([[ix[c,int(r)] for r in CORE] for c in chains]);cc=ca[coreix];cpl=cp[coreix]
            atommap=pd.read_csv(source(idir/f'sample_{sample}_atom_residue_token_map.tsv'),sep='\t')
            cifpath=next((idir/'original_extracted').rglob(next(k for k in model['files'] if k.endswith('.cif'))))
            cif=MMCIF2Dict(str(source(cifpath)))
            xyz=np.array([cif['_atom_site.Cartn_x'],cif['_atom_site.Cartn_y'],cif['_atom_site.Cartn_z']],float).T
            at=np.array(atommap.token_index_0based,int);ap=np.array(atommap.atom_plddt_0_100,float)
            assert len(xyz)==len(atommap) and np.array_equal(np.arange(len(xyz)),atommap.atom_index_0based)
            assert np.array_equal(np.array(cif['_atom_site.label_asym_id']),atommap.chain.astype(str))
            assert np.array_equal(np.array(cif['_atom_site.label_seq_id'],int),atommap.residue_1based)
            cai=np.flatnonzero(atommap.atom_name=='CA');assert np.max(abs(xyz[cai]-ca[at[cai]]))<1e-6
            heavy=~np.isin(np.array(cif['_atom_site.type_symbol']),['H','D']);xyz=xyz[heavy];at=at[heavy];ap=ap[heavy]
            mats,clash,pairdata=contacts(xyz,at,ap,tc,tr,n);d,d70,d80=mats;pm=np.maximum(pae,pae.T)
            raw=d<4.5;qualified=(d70<4.5)&(pm<=10)
            aligned=fit(cc,ref['ca']);perm=aligned['perm'];mapped={r:chains[int(p)] for r,p in zip('ABCDE',perm)}
            inv={v:k for k,v in mapped.items()}
            metrics=base|{'target_chains':','.join(target),'WT5_target_aggregation':'mean_of_5_within_model' if group=='WT5' else 'unique_variant','chain_map_ref_to_prediction':json.dumps(mapped),'RMSD_2P1B_core99_A':aligned['rms'],'RMSD_second_permutation_A':aligned['second'],'RMSD_permutation_gap_A':aligned['second']-aligned['rms'],'core_CA_plddt_mean':float(cpl.mean()),'iptm_full':model['summary'].get('iptm'),'ptm_full':model['summary'].get('ptm'),'server_has_clash':model['summary'].get('has_clash')}
            for rn,rr in refs.items():
                f=aligned if rn=='2P1B' else fit(cc,rr['ca']);metrics[f'RMSD_{rn}_core99_A']=f['rms']
                for slot,ci in enumerate(f['perm']):
                    chainsrows.append(base|{'reference':rn,'reference_chain':'ABCDE'[slot],'prediction_chain':chains[ci],'is_variant':group!='WT5' and chains[ci] in target,'RMSD_after_global_fit_A':float(np.sqrt(np.mean(np.sum((f['aligned'][slot]-rr['ca'][slot])**2,1)))),'RMSD_independent_chain_A':local_rms(cc[ci],rr['ca'][slot]),'mean_CA_plddt':float(cpl[ci].mean())})
            for cutoff in [70,80]:
                mask=np.all(cpl>=cutoff,axis=0);cnt=int(mask.sum());metrics[f'core99_positions_all5_pLDDTge{cutoff}']=cnt
                metrics[f'RMSD_mask{cutoff}_2P1B_A']=fit(cc[:,mask],ref['ca'][:,mask])['rms'] if cnt>=80 else np.nan
            native=ref['contacts'][4.5]
            ti=np.array([ix[mapped[a[0]],a[1]] for a,b in native]);tj=np.array([ix[mapped[b[0]],b[1]] for a,b in native])
            metrics['native_core_contact_denominator']=len(native);metrics['native_core_contact_recall']=float(raw[ti,tj].mean());metrics['native_core_contact_qualified_recall']=float(qualified[ti,tj].mean())
            for label,cut,conf,pcut in [('primary',4.5,70,10),('distance4',4,70,10),('distance5',5,70,10),('confidence80',4.5,80,10),('PAE5',4.5,70,5)]:
                # Reference denominator follows matching distance for distance sensitivity.
                nat=ref['contacts'][cut]; ii=np.array([ix[mapped[a[0]],a[1]] for a,b in nat]);jj=np.array([ix[mapped[b[0]],b[1]] for a,b in nat]);dm=d80 if conf==80 else d70
                sensitivity.append(base|{'setting':label,'distance_A':cut,'atom_plddt':conf,'max_bidirectional_PAE_A':pcut,'native_denominator':len(nat),'native_recall':float((d[ii,jj]<cut).mean()),'qualified_native_recall':float(((dm[ii,jj]<cut)&(pm[ii,jj]<=pcut)).mean())})
            deg={c:0 for c in chains};target_native=[];target_q=[];corepa=[]
            for a,b in itertools.combinations(chains,2):
                ia=coreix[chains.index(a)];ib=coreix[chains.index(b)];grid=np.ix_(ia,ib);count=int(raw[grid].sum());support=int(qualified[grid].sum());edge=count>=5
                if edge:deg[a]+=1;deg[b]+=1
                adj=tuple(sorted((inv[a],inv[b]))) in set(tuple(sorted((x[0],y[0]))) for x,y in native)
                edgerows.append(base|{'chain_a':a,'chain_b':b,'ref_chain_a':inv[a],'ref_chain_b':inv[b],'native_adjacent':adj,'core_residue_pair_contacts':count,'qualified_core_pair_contacts':support,'edge_ge5':edge,'mean_bidirectional_core_PAE_A':float(pm[grid].mean()),'median_bidirectional_core_PAE_A':float(np.median(pm[grid]))})
                corepa.extend(pm[grid].ravel())
            metrics['core_graph_edges_ge5']=sum(deg.values())/2;metrics['core_degree_min']=min(deg.values());metrics['core_degree_max']=max(deg.values());metrics['crosschain_core_PAE_median_A']=float(np.median(corepa));metrics.update(clash)
            for t in target:
                is_t=(tc[ti]==t)|(tc[tj]==t);target_native.append(float(raw[ti[is_t],tj[is_t]].mean()));target_q.append(float(qualified[ti[is_t],tj[is_t]].mean()))
            metrics['target_native_recall_symmetry_mean']=float(np.mean(target_native));metrics['target_native_qualified_recall_symmetry_mean']=float(np.mean(target_q))
            # Keep every clash explicitly, including native non-neighbor chain pairs.
            ai,aj,ad,ati,atj=pairdata
            for k in np.flatnonzero((tc[ati]!=tc[atj])&(ad<2.)):
                a,b=int(ati[k]),int(atj[k]);clashrows.append(base|{'atom_index_heavy_i':int(ai[k]),'atom_index_heavy_j':int(aj[k]),'chain_i':tc[a],'residue_i':int(tr[a]),'chain_j':tc[b],'residue_j':int(tr[b]),'distance_A':float(ad[k]),'both_atom_pLDDTge70':bool(ap[ai[k]]>=70 and ap[aj[k]]>=70),'native_adjacent':tuple(sorted((inv[tc[a]],inv[tc[b]]))) in set(tuple(sorted((x[0],y[0]))) for x,y in native)})
            for c in chains:
                for region,rs in REGIONS.items():
                    idx=np.flatnonzero((tc==c)&np.isin(tr,rs))
                    if not len(idx):continue
                    atoms=np.isin(at,idx)
                    confrows.append(base|{'chain':c,'target':c in target,'region':region,'n_residues':len(idx),'CA_plddt_mean':float(cp[idx].mean()),'atom_plddt_mean':float(ap[atoms].mean()),'fraction_CA_ge70':float((cp[idx]>=70).mean()),'fraction_atom_ge70':float((ap[atoms]>=70).mean())})
                for i in np.flatnonzero(tc==c):resconf.append(base|{'chain':c,'residue':int(tr[i]),'CA_plddt_0_100':float(cp[i]),'atom_plddt_mean_0_100':float(ap[at==i].mean())})
            # Regions are not fitted as rigid bodies; low-PAE contacts are reported separately.
            target_reg=[]
            for t in target:
                for rname,rs in REGIONS.items():
                    ir=np.flatnonzero((tc==t)&np.isin(tr,rs))
                    for partner in ['other_retained1_223','other_core99','other_NLS','own_tail']:
                        if partner=='other_retained1_223':ip=np.flatnonzero((tc!=t)&(tr<=223))
                        elif partner=='other_core99':ip=np.flatnonzero((tc!=t)&np.isin(tr,CORE))
                        elif partner=='other_NLS':ip=np.flatnonzero((tc!=t)&np.isin(tr,np.r_[152:158,191:198]))
                        else:ip=np.flatnonzero((tc==t)&(tr>=224))
                        rr=base|{'target_chain':t,'target_region':rname,'partner':partner,'n_target':len(ir),'n_partner':len(ip)}
                        if not len(ir) or not len(ip):
                            regrows.append(rr|{'status':'NOT_APPLICABLE'});continue
                        grid=np.ix_(ir,ip);eligible=np.ones((len(ir),len(ip)),bool)
                        if partner=='own_tail':eligible=np.abs(tr[ir,None]-tr[None,ip])>10
                        denom=int(eligible.sum())
                        if denom==0:regrows.append(rr|{'status':'NO_ELIGIBLE_PAIRS'});continue
                        rc=raw[grid]&eligible; qc=qualified[grid]&eligible
                        rr.update(status='COMPUTED',eligible_residue_pairs=denom,raw_pairs=int(rc.sum()),qualified_pairs=int(qc.sum()),raw_pair_fraction=float(rc.sum()/denom),qualified_pair_fraction=float(qc.sum()/denom),fraction_target_raw_contact=float(rc.any(1).mean()),fraction_target_qualified_contact=float(qc.any(1).mean()),bidirectional_PAE_median_A=float(np.median(pm[grid][eligible])),bidirectional_PAE_mean_A=float(pm[grid][eligible].mean()),target_CA_plddt_mean=float(cp[ir].mean()))
                        regrows.append(rr);target_reg.append(rr)
                        if rname=='tail' and partner=='other_retained1_223':
                            for ii,jj in zip(*np.where(rc)):
                                contactdetail.append(base|{'target_chain':t,'target_residue':int(tr[ir[ii]]),'partner_chain':tc[ip[jj]],'partner_residue':int(tr[ip[jj]]),'min_heavy_distance_A':float(d[ir[ii],ip[jj]]),'min_distance_both_atoms_ge70_A':float(d70[ir[ii],ip[jj]]) if np.isfinite(d70[ir[ii],ip[jj]]) else None,'bidirectional_PAE_A':float(pm[ir[ii],ip[jj]]),'qualified':bool(qc[ii,jj])})
                # NLS-to-own-tail and tail-to-others make retained-site changes interpretable.
            for rname in ['NLS152_157','NLS191_197','acidic120_132','acidic161_188','breakpoint204_223','tail']:
                for p in ['other_retained1_223','own_tail']:
                    q=[r for r in target_reg if r['target_region']==rname and r['partner']==p]
                    for metric in ['raw_pairs','qualified_pairs','qualified_pair_fraction','fraction_target_qualified_contact','bidirectional_PAE_median_A','target_CA_plddt_mean']:
                        metrics[f'{rname}__{p}__{metric}']=float(np.mean([r[metric] for r in q])) if q else np.nan
            rows.append(metrics);models.append(base|{'core':cc,'core_plddt':cpl,'target_index':chains.index(target[0]) if group!='WT5' else None,'aligned':aligned['aligned'],'pae':pae if sample==0 else None,'token_chain':tc if sample==0 else None,'token_res':tr if sample==0 else None})
    df=table('model_metrics.tsv',rows);table('chain_core_RMSD.tsv',chainsrows);edges=table('chain_interface_graph.tsv',edgerows);table('region_contacts.tsv',regrows);table('region_confidence.tsv',confrows);table('per_residue_confidence.tsv',resconf);sens=table('threshold_sensitivity.tsv',sensitivity);table('target_tail_contacts.tsv',contactdetail)
    table('atom_near_overlaps.tsv',clashrows or [{'status':'NO_CROSSCHAIN_HEAVY_ATOM_PAIRS_BELOW_2A'}]);table('input_parameters.tsv',inputs)
    numeric=[c for c in df.select_dtypes(include=np.number).columns if c not in ['sample']]
    tasks=df.groupby(['group','job','seed'])[numeric].agg(['median','min','max']);tasks.columns=['__'.join(c) for c in tasks.columns];tasks=tasks.reset_index();tasks.to_csv(OUT/'task_metrics.tsv',sep='\t',index=False)
    tasklong=[]
    for g,sub in tasks.groupby('group'):
        for c in numeric:
            a=sub[c+'__median'].dropna()
            tasklong.append({'group':g,'metric':c,'n_tasks':len(a),'median_task_medians':float(a.median()) if len(a) else np.nan,'min_task_median':float(a.min()) if len(a) else np.nan,'max_task_median':float(a.max()) if len(a) else np.nan})
    table('group_task_summary.tsv',tasklong)
    # Separate model-to-model stability, same geometry rule for all comparisons.
    pr=[]
    for i,a in enumerate(models):
        for b in models[i+1:]:
            perms=PERMS
            if a['target_index'] is not None and b['target_index'] is not None:perms=PERMS[PERMS[:,b['target_index']]==a['target_index']]
            f=fit(a['core'],b['core'],perms)
            pr.append({'group_a':a['group'],'group_b':b['group'],'job_a':a['job'],'job_b':b['job'],'seed_a':a['seed'],'seed_b':b['seed'],'sample_a':a['sample'],'sample_b':b['sample'],'same_task':a['job']==b['job'],'same_seed':a['seed']==b['seed'],'variant_identity_constraint':a['target_index'] is not None and b['target_index'] is not None,'n_permutations':len(perms),'core99_pentamer_RMSD_A':f['rms']})
    pair=table('pairwise_core_stability.tsv',pr)
    ps=pair.groupby(['group_a','group_b','job_a','job_b','seed_a','seed_b']).core99_pentamer_RMSD_A.agg(['count','median','min','max']).reset_index();ps.to_csv(OUT/'taskpair_core_stability.tsv',sep='\t',index=False)
    # Symmetry-collapsed partner residue footprints; a contact does not become
    # a new replicate because it occurs at another equivalent WT chain.
    detail=pd.DataFrame(contactdetail)
    if len(detail):
        stable=[]
        detail['residue_pair']=list(zip(detail.target_residue,detail.partner_residue))
        for (g,j,s),sub in detail.groupby(['group','job','seed']):
            for (r,p),v in sub.groupby('residue_pair'):
                stable.append({'group':g,'job':j,'seed':s,'target_residue':r,'partner_retained_residue':p,'n_models_raw_contact':v['sample'].nunique(),'n_models_qualified_contact':v.loc[v.qualified,'sample'].nunique(),'n_models_total':5,'WT5_equivalent_chain_union':g=='WT5'})
        table('task_tail_contact_persistence.tsv',stable)
    figures(df,tasks,models,edges,sens,ps)
    report(df,tasks,tasklong,ps,inputs,sens,clashrows)
    table('source_hashes.tsv',[{'path':p,'sha256':h} for p,h in sorted(sources.items())])
    savej(OUT/'ACCEPTANCE.json',{'status':'COMPLETED_GEOMETRY_COMPARISON_NOT_CAUSAL_VALIDATION','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'models':len(df),'tasks':len(tasks),'models_per_group':df.groupby('group').size().to_dict(),'tasks_per_group':tasks.groupby('group').size().to_dict(),'core_positions':CORE.tolist(),'units':'Angstrom; atom pLDDT 0-100','engineered_tests_excluded':True,'all_samples_included':True,'biological_replicates':1,'source_hash_manifest_sha256':sha(OUT/'source_hashes.tsv'),'limitations':['server internal model weights version not exported','candidate protein expression and in vivo stoichiometry not established','full-length low-confidence tail orientations not treated as fixed','computational task seeds are not biological replicates']})
    table('output_hashes.tsv',[{'path':str(p),'sha256':sha(p)} for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='output_hashes.tsv'])
    print('COMPLETED 45 models / 9 tasks',flush=True)

def finishfig(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=190,bbox_inches='tight');fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)

def figures(df,tasks,models,edges,sens,ps):
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,3,figsize=(13,7))
    metrics=['RMSD_2P1B_core99_A','native_core_contact_recall','native_core_contact_qualified_recall','crosschain_core_PAE_median_A','target_native_qualified_recall_symmetry_mean','iptm_full']
    for ax,m in zip(axs.flat,metrics):
        for k,g in enumerate(GROUPS):
            y=df.loc[df.group==g,m].to_numpy();ax.scatter(k+np.linspace(-.16,.16,len(y)),y,s=13,color=COLORS[g],alpha=.5)
            z=tasks.loc[tasks.group==g,m+'__median'];ax.scatter(k+np.linspace(-.10,.10,len(z)),z,marker='D',s=45,edgecolor='black',linewidth=.5,color=COLORS[g])
        ax.set_xticks(range(3),['WT5','4WT+trunc','4WT+fusion'],rotation=15);ax.set_title(m.replace('_',' '));ax.grid(axis='y',alpha=.2)
    fig.suptitle('All 45 models (small dots), 9 task medians (diamonds); no biological replication',fontsize=12);fig.tight_layout();finishfig(fig,'core_interface_comparison')
    fig=plt.figure(figsize=(13,4))
    for k,g in enumerate(GROUPS):
        ax=fig.add_subplot(1,3,k+1,projection='3d')
        for m in models:
            if m['group']!=g:continue
            for c in m['aligned']:
                for cut in [np.arange(20),np.arange(20,99)]:ax.plot(*c[cut].T,color=COLORS[g],alpha=.13,lw=.6)
        ax.set_title(g+' | 15 models, fixed 99 CA/chain');ax.view_init(80,30);ax.set_axis_off();ax.set_box_aspect((1,1,.6))
    fig.suptitle('Core-only overlays aligned to experimental 2P1B A-E; tails not rigidly positioned');finishfig(fig,'core_overlays')
    fig,axs=plt.subplots(3,3,figsize=(12,11))
    for row,g in enumerate(GROUPS):
        ms=sorted([m for m in models if m['group']==g and m['sample']==0],key=lambda x:x['seed'])
        for ax,m in zip(axs[row],ms):
            im=ax.imshow(m['pae'],vmin=0,vmax=31.75,cmap='Greens_r',interpolation='nearest',rasterized=True)
            tc=m['token_chain'];ends=np.flatnonzero(tc[:-1]!=tc[1:])+.5
            for e in ends:ax.axhline(e,color='grey',lw=.4);ax.axvline(e,color='grey',lw=.4)
            ax.set_title(g+' seed '+m['seed']+' sample 0');ax.set_xlabel('token (original chain order)');ax.set_ylabel('token')
    fig.subplots_adjust(right=.9,hspace=.35,wspace=.3);fig.colorbar(im,cax=fig.add_axes([.93,.2,.015,.6]),label='PAE (A)');finishfig(fig,'PAE_all_tasks_sample0')
    reg=pd.read_csv(OUT/'region_contacts.tsv',sep='\t');q=reg[(reg.partner=='other_retained1_223')&(reg.target_region.isin(['NLS152_157','NLS191_197','acidic120_132','acidic161_188','breakpoint204_223','tail']))]
    # Collapse WT5 target chains within each model before task medians.
    q=q.groupby(['group','job','sample','target_region'])[['raw_pairs','qualified_pairs','bidirectional_PAE_median_A']].mean().reset_index().groupby(['group','job','target_region']).median(numeric_only=True).reset_index()
    fig,axs=plt.subplots(1,3,figsize=(14,4));regions=['NLS152_157','NLS191_197','acidic120_132','acidic161_188','breakpoint204_223','tail']
    for ax,metric in zip(axs,['raw_pairs','qualified_pairs','bidirectional_PAE_median_A']):
        for k,g in enumerate(GROUPS):
            for i,r in enumerate(regions):
                y=q.loc[(q.group==g)&(q.target_region==r),metric].dropna();ax.scatter(i+(k-1)*.18+np.linspace(-.035,.035,len(y)),y,s=24,color=COLORS[g],label=g if i==0 else None)
        ax.set_xticks(range(6),['NLS1','NLS2','acid1','acid2','breakpoint','tail'],rotation=35);ax.set_title(metric.replace('_',' '));ax.grid(axis='y',alpha=.2)
    axs[0].legend(fontsize=8);fig.suptitle('Target regions to other retained NPM1 1-223: each dot is one task median');fig.tight_layout();finishfig(fig,'target_region_contacts')

def report(df,tasks,summary,ps,inputs,sens,clashes):
    lookup={(r['group'],r['metric']):r for r in summary}
    def val(g,m):
        r=lookup[g,m]
        if not r['n_tasks']:return 'NA'
        return f"{r['median_task_medians']:.4g} [{r['min_task_median']:.4g}, {r['max_task_median']:.4g}]"
    lines=['# [deidentified_zh_text]：v6 [deidentified_zh_text]','','[deidentified_zh_text]：**[deidentified_zh_text]**[deidentified_zh_text]AlphaFold Server ZIP[deidentified_zh_text]；**[deidentified_zh_text]**[deidentified_zh_text]。[deidentified_zh_text]2P1B/5EHD[deidentified_zh_text]。','','## [deidentified_zh_text]','','**[deidentified_zh_text]：**9[deidentified_zh_text]、45[deidentified_zh_text]；WT5、4WT+[deidentified_zh_text]、4WT+[deidentified_zh_text]3[deidentified_zh_text]/15[deidentified_zh_text]，[deidentified_zh_text]20261117/18/19。[deidentified_zh_text]。[deidentified_zh_text]99[deidentified_zh_text]CA/[deidentified_zh_text]（15–117，[deidentified_zh_text]35–38）；WT5[deidentified_zh_text]5[deidentified_zh_text]。[deidentified_zh_text]3[deidentified_zh_text] [[deidentified_zh_text], [deidentified_zh_text]]，[deidentified_zh_text]5[deidentified_zh_text]。','','|[deidentified_zh_text]|WT5|4WT+[deidentified_zh_text]|4WT+[deidentified_zh_text]|','|---|---|---|---|']
    for m in ['RMSD_2P1B_core99_A','RMSD_5EHD_core99_A','native_core_contact_recall','native_core_contact_qualified_recall','target_native_qualified_recall_symmetry_mean','crosschain_core_PAE_median_A','core_graph_edges_ge5','core_CA_plddt_mean','iptm_full']:
        lines.append('|'+m+'|'+'|'.join(val(g,m) for g in GROUPS)+'|')
    lines+=['','**[deidentified_zh_text]：**[deidentified_zh_text]ipTM[deidentified_zh_text]、[deidentified_zh_text]；[deidentified_zh_text]ipTM[deidentified_zh_text]NPM1[deidentified_zh_text]。[deidentified_zh_text]。[deidentified_zh_text]4:1[deidentified_zh_text]，[deidentified_zh_text]。','','## [deidentified_zh_text]','','[deidentified_zh_text]RMSD[deidentified_zh_text]；[deidentified_zh_text]，[deidentified_zh_text]4[deidentified_zh_text]WT[deidentified_zh_text]；[deidentified_zh_text]WT5[deidentified_zh_text]120[deidentified_zh_text]。','','|[deidentified_zh_text]|[deidentified_zh_text]|[deidentified_zh_text]Å|[deidentified_zh_text]Å|','|---|---:|---:|---:|']
    for a,b in itertools.combinations(GROUPS,2):
        q=ps[((ps.group_a==a)&(ps.group_b==b))|((ps.group_a==b)&(ps.group_b==a))]
        lines.append(f'|{a} vs {b}|{len(q)}|{q["median"].median():.4g}|{q["median"].min():.4g}–{q["median"].max():.4g}|')
    lines+=['','## [deidentified_zh_text]、NLS[deidentified_zh_text]','','[deidentified_zh_text]4[deidentified_zh_text]NPM1 1–223。[deidentified_zh_text]<4.5Å、[deidentified_zh_text]pLDDT≥70、[deidentified_zh_text]token PAE[deidentified_zh_text]≤10Å。[deidentified_zh_text]；[deidentified_zh_text]，[deidentified_zh_text]。','','|[deidentified_zh_text]/[deidentified_zh_text]|WT5|4WT+[deidentified_zh_text]|4WT+[deidentified_zh_text]|','|---|---|---|---|']
    for r in ['NLS152_157','NLS191_197','acidic120_132','acidic161_188','breakpoint204_223','tail']:
        for m in ['raw_pairs','qualified_pairs','bidirectional_PAE_median_A']:
            key=f'{r}__other_retained1_223__{m}';lines.append('|'+r+'/'+m+'|'+'|'.join(val(g,key) for g in GROUPS)+'|')
    nclash=int(df['crosschain_atom_pairs_lt_1.5A'].sum());nnear=int(df['crosschain_atom_pairs_lt_2.0A'].sum())
    lines += ['',f'**[deidentified_zh_text]：**45[deidentified_zh_text]<1.5Å[deidentified_zh_text]{nclash}，<2Å[deidentified_zh_text]{nnear}。[deidentified_zh_text]；[deidentified_zh_text]/[deidentified_zh_text]，[deidentified_zh_text]atom_near_overlaps.tsv。[deidentified_zh_text]has_clash[deidentified_zh_text]，[deidentified_zh_text]。','','## [deidentified_zh_text]','','[deidentified_zh_text]4.5Å/[deidentified_zh_text]pLDDT70/[deidentified_zh_text]PAE10Å；[deidentified_zh_text]4Å、5Å、pLDDT80[deidentified_zh_text]PAE5Å。[deidentified_zh_text]45[deidentified_zh_text]threshold_sensitivity.tsv。[deidentified_zh_text]99[deidentified_zh_text]，[deidentified_zh_text]5[deidentified_zh_text]70[deidentified_zh_text]80[deidentified_zh_text]，[deidentified_zh_text]80[deidentified_zh_text]；[deidentified_zh_text]NA，[deidentified_zh_text]。','','**[deidentified_zh_text]：**[deidentified_zh_text]、[deidentified_zh_text]。[deidentified_zh_text]H2，[deidentified_zh_text]、[deidentified_zh_text]ETP[deidentified_zh_text]。H2[deidentified_zh_text]，[deidentified_zh_text]/[deidentified_zh_text]PAE[deidentified_zh_text]；[deidentified_zh_text]，[deidentified_zh_text]。','','## [deidentified_zh_text]','','- [deidentified_zh_text]ZIP、intake[deidentified_zh_text]；source_hashes.tsv[deidentified_zh_text]SHA256。','- [deidentified_zh_text]/[deidentified_zh_text]input_parameters.tsv；[deidentified_zh_text]、[deidentified_zh_text]、[deidentified_zh_text]、[deidentified_zh_text]。','- [deidentified_zh_text]AF3[deidentified_zh_text]Å、[deidentified_zh_text]pLDDT0–100[deidentified_zh_text]token PAE[deidentified_zh_text]intake[deidentified_zh_text]；CA[deidentified_zh_text]/[deidentified_zh_text]。[deidentified_zh_text]MSA[deidentified_zh_text]。','- [deidentified_zh_text]MSA[deidentified_zh_text]，[deidentified_zh_text]MSA[deidentified_zh_text]；[deidentified_zh_text]。','- [deidentified_zh_text]/[deidentified_zh_text]，[deidentified_zh_text]/[deidentified_zh_text]model_metrics.tsv；[deidentified_zh_text]。','- [deidentified_zh_text]QC[deidentified_zh_text]2P1B/5EHD[deidentified_zh_text]0.48549Å，[deidentified_zh_text]/[deidentified_zh_text]0，[deidentified_zh_text]MATHEMATICAL_QC.json。[deidentified_zh_text]45[deidentified_zh_text]。','- [deidentified_zh_text]/[deidentified_zh_text]；[deidentified_zh_text]1。','','## [deidentified_zh_text]','','[deidentified_zh_text]、[deidentified_zh_text]、[deidentified_zh_text]、[deidentified_zh_text]ETP[deidentified_zh_text]。[deidentified_zh_text]。','','[deidentified_zh_text]：core_interface_comparison.png、core_overlays.png、PAE_all_tasks_sample0.png、target_region_contacts.png（[deidentified_zh_text]PDF）。PAE[deidentified_zh_text]sample0，[deidentified_zh_text]45[deidentified_zh_text]。']
    (OUT/'ASSEMBLY_COMPARISON_CN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__': main()
