# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""CPU-only final v2 postprocessing. Never modifies runs, initial analysis, or simulation settings.

Reads completed, hash-matched snapshots only. Per-observable convergence gates all
scientific comparisons; fold/domain readouts remain engineering diagnostics.
"""
import argparse, collections, datetime, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import mdtraj as md
import yaml
from calvados.build import geometry_from_pdb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
CORE=np.r_[np.arange(14,34),np.arange(36,117)]  # residue IDs15..34 plus37..117, one discontinuous domain
EXPECTED={'wt':294,'trunc':223,'fusion':539,'tail':316}
VERSION='v2_per_observable_and_local_domain_QC_20261123'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read_json(path):return json.loads(Path(path).read_text())
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def ess(x):
    """Same initial-positive-pair autocorrelation ESS definition as v1, no infinity for constants."""
    x=np.asarray(x,float);n=len(x)
    if n<50 or not np.isfinite(x).all():return None
    y=x-x.mean()
    if np.var(y)<1e-18:return None
    f=np.fft.rfft(y,n=2*n)
    ac=np.fft.irfft(f*np.conjugate(f))[:n]/np.arange(n,0,-1);ac/=ac[0]
    pairs=[]
    for k in range(1,n-1,2):
        pair=float(ac[k]+ac[k+1])
        if pair<=0:break
        pairs.append(pair)
    return min(float(n),n/max(1.,1+2*sum(pairs)))
def split_rhat(chains):
    """Traditional (not rank-normalized) split Rhat; equal first/last half length."""
    if len(chains)!=3:return None
    n=min(map(len,chains))//2
    if n<25:return None
    a=np.array([part for x in chains for part in (x[:n],x[-n:])])
    if not np.isfinite(a).all():return None
    w=np.var(a,axis=1,ddof=1).mean()
    if w<1e-18:return None
    b=n*np.var(a.mean(axis=1),ddof=1)
    return float(np.sqrt(((n-1)/n*w+b/n)/w))
def rg(x):return np.sqrt(np.mean(np.sum((x-x.mean(axis=1,keepdims=True))**2,axis=2),axis=1))
def unwrap(x,box):
    d=np.diff(x,axis=1);d-=box*np.round(d/box)
    return np.concatenate([np.zeros((len(x),1,3)),np.cumsum(d,axis=1)],axis=1),d
def contact(x,ids,targets,exclude=10,cutoff=.8):
    pairs=np.array([(i,j) for i in ids for j in targets if abs(i-j)>exclude],int)
    if not len(pairs):return np.full(len(x),np.nan),np.full(len(x),np.nan)
    pairfrac=np.empty(len(x));resfrac=np.empty(len(x));chunksize=256
    local=[np.flatnonzero(pairs[:,0]==i) for i in ids]
    for start in range(0,len(x),chunksize):
        b=x[start:start+chunksize]
        hits=np.sum((b[:,pairs[:,0]]-b[:,pairs[:,1]])**2,axis=2)<cutoff**2
        pairfrac[start:start+len(b)]=hits.mean(axis=1)
        anyhits=np.stack([hits[:,j].any(axis=1) if len(j) else np.zeros(len(b),bool) for j in local],axis=1)
        resfrac[start:start+len(b)]=anyhits.mean(axis=1)
    return pairfrac,resfrac
def kabsch_rmsd(x,ref):
    """Unweighted COM-bead Kabsch RMSD in nm, reflection disallowed."""
    a=np.asarray(x,float)-np.mean(x,axis=1,keepdims=True)
    b=np.asarray(ref,float)-np.mean(ref,axis=0)
    u,_,vh=np.linalg.svd(np.einsum('fij,ik->fjk',a,b))
    sign=np.linalg.det(u@vh);u[:,:,-1]*=np.where(sign<0,-1.,1.)[:,None]
    aligned=a@(u@vh)
    return np.sqrt(np.mean(np.sum((aligned-b)**2,axis=2),axis=1))
def domain_ids(domain):
    intervals=[domain] if isinstance(domain[0],int) else domain
    return np.concatenate([np.arange(a-1,b) for a,b in intervals])
def native_contact_fraction(x,ref,ids,cutoff):
    """Reference d<=forcefield cutoff; j-i>=2 matches restraint eligibility; same cutoff at each frame."""
    pairs=np.array([(int(i),int(j)) for i in ids for j in ids if j>=i+2 and np.linalg.norm(ref[i]-ref[j])<=cutoff],int)
    if not len(pairs):return np.full(len(x),np.nan),pairs
    q=np.empty(len(x))
    for start in range(0,len(x),256):
        b=x[start:start+256]
        q[start:start+len(b)]=(np.sum((b[:,pairs[:,0]]-b[:,pairs[:,1]])**2,axis=2)<=cutoff**2).mean(axis=1)
    return q,pairs

def snapshot_guard(case,root,done=None):
    """completed.json is required; execution state alone is not a completion indicator."""
    case=Path(case);done=read_json(case/'completed.json') if done is None else done
    if done.get('state')!='SEGMENT_COMPLETED':raise ValueError('completion receipt is not SEGMENT_COMPLETED')
    execution=read_json(case/'execution.json')
    expected_end=int(execution['previous_total_steps'])+int(execution['steps_this_segment'])
    if expected_end!=int(done['total_steps']) or execution['utc']!=done['utc']:
        raise ValueError('a newer execution segment lacks a matching completion receipt')
    # Worker intentionally leaves execution.state=RUNNING after a successful segment.
    method=case.parent.name
    batch_path=root/('GO_BATCH_STATUS.json' if method=='go' else 'BATCH_STATUS.json')
    if batch_path.exists() and 'runs' in case.parts:
        batch=read_json(batch_path)
        active=str(batch.get('active_run') or '')
        if batch.get('status')=='RUNNING' and (active==case.name or active.endswith('/'+case.name)):
            raise ValueError('BATCH_STATUS lists this trajectory as active; postpone until dependency completes')
    dcd=case/f'{done["construct"]}.dcd'
    if sha(dcd)!=done['trajectory_sha256']:raise ValueError('DCD hash differs from completed receipt')
    if sha(case/'restart.chk')!=done['checkpoint_sha256']:raise ValueError('checkpoint hash differs from completed receipt')
    if sha(case/'system.xml')!=done['system_sha256']:raise ValueError('System XML hash differs from completed receipt')
    return dict(completed_json_sha256=sha(case/'completed.json'),execution_json_sha256=sha(case/'execution.json'),trajectory_sha256=done['trajectory_sha256'],checkpoint_sha256=done['checkpoint_sha256'],system_sha256=done['system_sha256'])

def measures(case,out,root=ROOT):
    """Load one completed snapshot and save observables exclusively under out."""
    case=Path(case).resolve();out=Path(out);done=read_json(case/'completed.json')
    before=snapshot_guard(case,root,done);name=done['construct'];rep=int(done['replicate'])
    protocol=read_json(root/'FROZEN_SIMULATION_PROTOCOL.json')
    if sha(root/'FROZEN_SIMULATION_PROTOCOL.json')!=done['protocol_sha256']:raise ValueError('Frozen protocol changed since simulation')
    cfg=yaml.safe_load((case/'config.yaml').read_text());comp=yaml.safe_load((case/'components.yaml').read_text())
    prov=read_json(case/'input_provenance.json');n=EXPECTED[name]
    assert done['beads']==prov['length']==n and comp['defaults']['use_com'] is True
    refpdb=root/'inputs'/f'{name}_rep1'/f'{name}.pdb'
    ownpdb=root/'inputs'/f'{name}_rep{rep}'/f'{name}.pdb'
    assert Path(comp['defaults']['pdb_folder']).resolve()==refpdb.parent.resolve(),'Reference must be fixed construct rep1'
    assert sha(ownpdb)==prov['input_pdb_sha256']
    ref,_=geometry_from_pdb(refpdb,use_com=True);own,_=geometry_from_pdb(ownpdb,use_com=True)
    initial=np.load(case/'initial_COM_coordinates_nm.npy')
    assert initial.shape==own.shape==(n,3) and np.isfinite(initial).all()
    initial_reconstruction_error=float(np.max(np.abs((initial-initial.mean(0))-(own-own.mean(0)))))
    if initial_reconstruction_error>1e-5:raise ValueError('Initial COM coordinates do not match PDB-derived residue COMs in nm')
    top=md.load(str(case/'initial_CG_topology.cif'))
    assert top.n_atoms==n and top.n_residues==n and all(len(list(r.atoms))==1 for r in top.topology.residues)
    cif_initial_error=float(np.max(np.abs(top.xyz[0].astype(float)-initial)))
    if cif_initial_error>2e-4:raise ValueError('Initial topology coordinate/nm mismatch beyond CIF rounding')
    t=md.load_dcd(str(case/f'{name}.dcd'),top=str(case/'initial_CG_topology.cif'))
    assert t.n_atoms==n and t.n_frames==done['frames']==int(done['total_steps'])//int(cfg['wfreq'])
    if not np.isfinite(t.xyz).all():raise ValueError('Nonfinite DCD coordinates')
    box=np.asarray(cfg['box'],float);assert np.array_equal(box,protocol['box_nm'])
    if t.unitcell_lengths is not None and not np.allclose(t.unitcell_lengths,box,atol=1e-4):raise ValueError('DCD unit cell differs from configured box in nm')
    x,diff=unwrap(t.xyz.astype(float),box)
    bondmax=float(np.linalg.norm(diff,axis=2).max())
    if bondmax>1.5:raise ValueError(f'Adjacent residue-COM distance {bondmax} nm exceeds engineering guard1.5nm')
    frame=np.arange(len(x))+1;d={'frame':frame,'integration_step':frame*int(cfg['wfreq']),'integration_time_ns':frame*int(cfg['wfreq'])*float(protocol['time_step_ps'])/1000,'Rg_whole_nm':rg(x)}
    roles={'Rg_whole_nm':'primary'};definitions={}
    def add(key,value,role='secondary',definition=''):
        d[key]=value;roles[key]=role;definitions[key]=definition
    if name!='tail':
        add('Rg_common_1_223_nm',rg(x[:,:223]),'primary','unweighted geometric radius of residue COM beads1..223')
        allidx=np.arange(n);tail=np.arange(223,n)
        for tag,a,b in [('NLS152_157',152,157),('NLS191_197',191,197)]:
            ids=np.arange(a-1,b)
            pair,any_=contact(x,ids,allidx,protocol['exclude_near_sequence_neighbors'],protocol['contact_cutoff_nm'])
            add(f'{tag}_distal_pair_fraction',pair)
            add(f'{tag}_to_distal_contact_fraction',any_,'primary','fraction of NLS beads with at least one eligible distal bead<0.8nm; not SASA')
            pair,any_=contact(x,ids,np.arange(223),protocol['exclude_near_sequence_neighbors'],protocol['contact_cutoff_nm'])
            add(f'{tag}_commonNPM1_pair_fraction',pair)
            pair,any_=contact(x,ids,tail,protocol['exclude_near_sequence_neighbors'],protocol['contact_cutoff_nm'])
            add(f'{tag}_tail_pair_fraction',pair);add(f'{tag}_tail_any_fraction',any_)
        for tag,a,b in [('acidic120_132',120,132),('acidic161_188',161,188)]:
            pair,any_=contact(x,np.arange(a-1,b),tail,protocol['exclude_near_sequence_neighbors'],protocol['contact_cutoff_nm'])
            add(f'{tag}_to_tail_contact_fraction',pair,'primary','fraction of eligible inter-region bead pairs<0.8nm; NA when tail absent')
        centroid=np.linalg.norm(x[:,:223].mean(axis=1)-x[:,223:].mean(axis=1),axis=1) if len(tail) else np.full(len(x),np.nan)
        add('NPM1_to_tail_centroid_distance_nm',centroid,'secondary','distance between unweighted geometric centroids of residue-COM beads, not mass-weighted region COM')
        add('QC_common_core_Kabsch_RMSD_nm',kabsch_rmsd(x[:,CORE],ref[CORE]),'engineering','fixed construct rep1 reference; residues15..34+37..117; no disease interpretation')
        q,pairs=native_contact_fraction(x,ref,CORE,float(comp['defaults']['cutoff_restr']))
        add('QC_common_core_native_contact_fraction',q,'engineering','reference contact distance<=0.9nm; sequence separation>=2; instantaneous same cutoff; not binding affinity')
    else:pairs=np.empty((0,2),int)
    domains=yaml.safe_load((Path(comp['defaults']['fdomains'])).read_text())[name]
    assert domains==protocol['domains'][name]==prov['domains_1based']
    domainrows=[]
    for i,domain in enumerate(domains,1):
        ids=domain_ids(domain)
        add(f'QC_domain{i}_Kabsch_RMSD_nm',kabsch_rmsd(x[:,ids],ref[ids]),'engineering','forcefield local domain, fixed construct rep1 reference')
        q,dp=native_contact_fraction(x,ref,ids,float(comp['defaults']['cutoff_restr']))
        add(f'QC_domain{i}_native_contact_fraction',q,'engineering','reference-contact geometric QC; does not enumerate Go weights or quantify disease')
        domainrows.append(dict(construct=name,replicate=rep,domain=i,residues_1based=json.dumps((ids+1).tolist()),reference_native_pairs=len(dp),reference_cutoff_nm=float(comp['defaults']['cutoff_restr']),definition='reference<=cutoff and current<=samecutoff; |i-j|>=2; every domain aligned independently'))
    after=snapshot_guard(case,root)
    if before!=after:raise ValueError('Completion/trajectory changed while reading; discard this snapshot')
    df=pd.DataFrame(d);start=int(float(protocol['ensemble_acceptance']['discard_fraction'])*len(df));ret=df.iloc[start:].copy()
    out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/f'{name}_rep{rep}_observables.tsv.gz',sep='\t',index=False,compression='gzip')
    qrow=dict(construct=name,replicate=rep,frames=len(df),retained_frames=len(ret),total_steps=done['total_steps'],maximum_adjacent_residueCOM_nm=bondmax,initial_COM_reconstruction_max_abs_nm=initial_reconstruction_error,initial_CIF_vs_COM_max_abs_nm=cif_initial_error,engineering_input_qc_pass=True,reference_type='fixed construct rep1 all-heavy-atom residue COM in nm',reference_pdb_sha256=sha(refpdb),initial_COM_sha256=sha(case/'initial_COM_coordinates_nm.npy'),protocol_sha256=done['protocol_sha256'],source_run=str(case),**before)
    meta=dict(roles=roles,definitions=definitions,domains=domainrows,scope='pure CPU numerical and conditional ensemble readouts; no molecular kinetics or pathogenicity inference')
    (out/f'{name}_rep{rep}_observable_metadata.json').write_text(json.dumps(meta,indent=2))
    return df,ret,qrow,roles,domainrows

def convergence_row(name,obs,role,chains,replicates,protocol):
    status='INCOMPLETE_THREE_TRAJECTORIES';rh=None;es=[];passed=False
    values=[np.asarray(c[obs].values,float) for c in chains]
    if len(values)==3 and replicates==[1,2,3]:
        if all(np.isnan(v).all() for v in values):status='NOT_APPLICABLE_NO_ELIGIBLE_PAIRS_OR_REGION'
        elif not all(np.isfinite(v).all() for v in values):status='NONFINITE_OR_INCONSISTENT_APPLICABILITY'
        else:
            es=[ess(v) for v in values];rh=split_rhat(values)
            passed=all(e is not None and e>=protocol['ensemble_acceptance']['minimum_per_trajectory_ESS'] for e in es) and rh is not None and rh<=protocol['ensemble_acceptance']['split_Rhat_max']
            status='PASS' if passed else 'NOT_CONVERGED_OR_UNINFORMATIVE'
    return dict(construct=name,observable=obs,role=role,trajectories=len(values),replicates=json.dumps(replicates),status=status,convergence_pass=passed,split_Rhat_traditional=rh,ESS_by_trajectory=json.dumps(es),min_ESS=min(es) if es and all(e is not None for e in es) else None,accepted_for_interpretation=passed and role!='engineering',rhat_definition='traditional split Rhat; not rank-normalized; first/last equal halves')

def analyze(method='harmonic',root=ROOT,allow_incomplete=False):
    root=Path(root).resolve();out=root/'analysis_final'/method;out.mkdir(parents=True,exist_ok=True)
    protocol=read_json(root/'FROZEN_SIMULATION_PROTOCOL.json');quality=[];stats=[];conv=[];domains=[];inventory=[];data={};roles={}
    for name in EXPECTED:
        data[name]=[];roles[name]={}
        for rep in range(1,4):
            case=root/'runs'/method/f'{name}_rep{rep}'
            if not (case/'completed.json').exists():inventory.append(dict(construct=name,replicate=rep,status='NOT_COMPLETED',reason='no completed.json'));continue
            try:
                df,ret,q,role,dr=measures(case,out/'trajectories',root)
                if yaml.safe_load((case/'components.yaml').read_text())['defaults']['restraint_type']!=method:raise ValueError('method does not match components')
            except Exception as exc:
                inventory.append(dict(construct=name,replicate=rep,status='REJECTED_SNAPSHOT',reason=str(exc)));continue
            inventory.append(dict(construct=name,replicate=rep,status='HASH_VALIDATED_COMPLETED',reason='DCD/checkpoint/completion checked before and after read'))
            quality.append(q);domains+=dr;roles[name].update(role);data[name].append((rep,ret))
            for obs,metric_role in role.items():
                v=ret[obs].to_numpy(float);finite=v[np.isfinite(v)]
                stats.append(dict(construct=name,replicate=rep,observable=obs,role=metric_role,retained_frames=len(v),finite_frames=len(finite),mean=float(finite.mean()) if len(finite) else None,q025=float(np.quantile(finite,.025)) if len(finite) else None,q975=float(np.quantile(finite,.975)) if len(finite) else None,ESS_IPS=ess(v),constant=bool(np.var(v)<1e-18) if np.isfinite(v).all() else None))
        same=[q for q in quality if q['construct']==name]
        ham_ok=len({q['system_sha256'] for q in same})<=1
        for obs,role in roles[name].items():
            row=convergence_row(name,obs,role,[d for _,d in data[name]],[r for r,_ in data[name]],protocol)
            if not ham_ok:row.update(status='HAMILTONIAN_MISMATCH',convergence_pass=False,accepted_for_interpretation=False)
            conv.append(row)
    cindex={(x['construct'],x['observable']):x for x in conv};comparison=[]
    for a,b in [('fusion','trunc'),('trunc','wt'),('fusion','wt')]:
        for obs in sorted(set(roles[a])&set(roles[b])):
            av=[s['mean'] for s in stats if s['construct']==a and s['observable']==obs and s['mean'] is not None]
            bv=[s['mean'] for s in stats if s['construct']==b and s['observable']==obs and s['mean'] is not None]
            if roles[a][obs]=='engineering' or roles[b][obs]=='engineering':continue
            accepted=bool(cindex[a,obs]['accepted_for_interpretation'] and cindex[b,obs]['accepted_for_interpretation'])
            diff=[x-y for x in av for y in bv]
            comparison.append(dict(comparison=f'{a}_minus_{b}',observable=obs,role=roles[a][obs],difference_of_trajectory_means=float(np.mean(av)-np.mean(bv)) if av and bv else None,minimum_pairwise_difference=min(diff) if diff else None,maximum_pairwise_difference=max(diff) if diff else None,accepted_for_interpretation=accepted,construct_a_status=cindex[a,obs]['status'],construct_b_status=cindex[b,obs]['status'],note='computational distribution comparison only; length affects wholechain/whole-tail metrics; no p-value or pathogenicity claim'))
    for filename,table in [('trajectory_inventory.tsv',inventory),('trajectory_acceptance.tsv',quality),('forcefield_domain_QC_definition.tsv',domains),('per_trajectory_statistics.tsv',stats),('convergence.tsv',conv),('comparisons.tsv',comparison)]:pd.DataFrame(table).to_csv(out/filename,sep='\t',index=False)
    statuses={}
    for name in EXPECTED:
        applicable=[c for c in conv if c['construct']==name and c['role']!='engineering' and c['status']!='NOT_APPLICABLE_NO_ELIGIBLE_PAIRS_OR_REGION']
        statuses[name]=len(data[name])==3 and bool(applicable) and all(c['convergence_pass'] for c in applicable)
    outcome=dict(version=VERSION,utc=utc(),method=method,trajectories_completed_and_hash_validated=len(quality),required_trajectories=12,construct_all_primary_secondary_pass=statuses,all_primary_secondary_observables_accepted=len(quality)==12 and all(statuses.values()),comparisons_accepted=sum(c['accepted_for_interpretation'] for c in comparison),comparisons_total=len(comparison),units='coordinates/Rg/distances/RMSD nm; geometric centroids are unweighted residue-COM bead centroids',pilot_excluded=True,core_QC_reference='fixed construct rep1 COM, common core15..34+37..117',scope='convergence-gated conditional model distributions; engineering QC is not biological interpretation',postprocessing_script_sha256=sha(Path(__file__)),protocol_sha256=sha(root/'FROZEN_SIMULATION_PROTOCOL.json'))
    (out/'ACCEPTANCE.json').write_text(json.dumps(outcome,indent=2))
    (out/'METHODS_CN.md').write_text('''# [deidentified_zh_text]v2\n\n[deidentified_zh_text]3[deidentified_zh_text]ESS≥100[deidentified_zh_text]split Rhat≤1.05；primary/secondary[deidentified_zh_text]，[deidentified_zh_text]accepted_for_interpretation[deidentified_zh_text]false。[deidentified_zh_text]ESS，[deidentified_zh_text]NA。Rhat[deidentified_zh_text]rank-normalized[deidentified_zh_text]，[deidentified_zh_text]。[deidentified_zh_text]20%，[deidentified_zh_text]/[deidentified_zh_text]。\n\n[deidentified_zh_text]MDTraj[deidentified_zh_text]nm，[deidentified_zh_text]CIF[deidentified_zh_text]COM npy、[deidentified_zh_text]PDB[deidentified_zh_text]COM。NPM1_to_tail_centroid_distance_nm[deidentified_zh_text]COM beads[deidentified_zh_text]，[deidentified_zh_text]。[deidentified_zh_text]15–34[deidentified_zh_text]37–117[deidentified_zh_text]；[deidentified_zh_text]rep1[deidentified_zh_text]。[deidentified_zh_text]，[deidentified_zh_text]Kabsch RMSD[deidentified_zh_text]native contact fraction。native contact[deidentified_zh_text]≤0.9nm[deidentified_zh_text]≥2，[deidentified_zh_text]≤0.9nm；[deidentified_zh_text]Go[deidentified_zh_text]。\n\n[deidentified_zh_text]completed.json[deidentified_zh_text]DCD/checkpoint/system hash[deidentified_zh_text]。execution.json[deidentified_zh_text]RUNNING[deidentified_zh_text]，[deidentified_zh_text]expected end/UTC[deidentified_zh_text]completed[deidentified_zh_text]BATCH_STATUS active_run；[deidentified_zh_text]hash，[deidentified_zh_text]。[deidentified_zh_text]RMSD/contact[deidentified_zh_text]。[deidentified_zh_text]analysis_final，[deidentified_zh_text]analysis[deidentified_zh_text]runs[deidentified_zh_text]。\n''',encoding='utf-8')
    if quality:
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for name,color in [('wt','#2077b4'),('trunc','#e88b22'),('fusion','#a147a9'),('tail','#3c9970')]:
            for k,(_,d) in enumerate(data[name]):
                for ax,obs in zip(axes,['Rg_whole_nm','Rg_common_1_223_nm']):
                    if obs in d:ax.plot(d['integration_time_ns'],d[obs],color=color,lw=.6,alpha=.6,label=name if k==0 else None)
        for ax,title in zip(axes,['Whole chain (length confounded)','Common NPM1 1-223']):ax.set(title=title,xlabel='CG integration time (ns)',ylabel='Unweighted residue-COM bead Rg (nm)');ax.legend()
        fig.suptitle(f'{method}: v2 diagnostics; per-observable convergence required')
        for ext in ('png','pdf','svg'):fig.savefig(out/f'Rg_diagnostics.{ext}',dpi=180)
        plt.close(fig)
    if len(quality)!=12 and not allow_incomplete:raise RuntimeError('Incomplete or unsafe trajectories; descriptive final outputs written, formal acceptance=false')
    return outcome

def validate_pilot(root=ROOT):
    root=Path(root).resolve();out=root/'analysis_final/pilot_validation';out.mkdir(parents=True,exist_ok=True)
    df,ret,q,roles,domains=measures(root/'pilot_full539',out,root)
    assert q['construct']=='fusion' and q['frames']==50 and q['total_steps']==50000
    assert 'NPM1_to_tail_COM_distance_nm' not in df and 'NPM1_to_tail_centroid_distance_nm' in df
    ref,_=geometry_from_pdb(root/'inputs/fusion_rep1/fusion.pdb',use_com=True)
    # Deterministic engineering transformations of the actual reference, not research observations.
    theta=.71;rot=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
    self_rmsd=float(kabsch_rmsd(ref[None,CORE,:],ref[CORE])[0]);rigid_rmsd=float(kabsch_rmsd((ref@rot+17.)[None,CORE,:],ref[CORE])[0])
    assert self_rmsd<1e-10 and rigid_rmsd<1e-10
    nq,npairs=native_contact_fraction(ref[None],ref,CORE,.9);assert nq[0]==1 and len(npairs)>0
    assert np.allclose(rg(ref[None]),rg((ref+19)[None]))
    assert ess(np.ones(200)) is None and split_rhat([np.ones(200)]*3) is None
    # Guard rejection checks alter only in-memory receipt copies; original files remain read-only.
    completed=read_json(root/'pilot_full539/completed.json');guard_checks=[]
    for label,change in [('newer_incomplete_segment',{'total_steps':completed['total_steps']+1000}),('trajectory_hash_mismatch',{'trajectory_sha256':'0'*64})]:
        try:snapshot_guard(root/'pilot_full539',root,{**completed,**change})
        except ValueError:guard_checks.append(label)
        else:raise AssertionError(f'Snapshot guard did not reject {label}')
    t=md.load_dcd(str(root/'pilot_full539/fusion.dcd'),top=str(root/'pilot_full539/initial_CG_topology.cif'))
    x,_=unwrap(t.xyz.astype(float),np.array([250.,250.,250.]))
    manual=np.linalg.norm(np.mean(x[0,:223],axis=0)-np.mean(x[0,223:],axis=0))
    assert np.isclose(manual,df['NPM1_to_tail_centroid_distance_nm'].iloc[0])
    nls=np.arange(151,157);pairs=np.array([(i,j) for i in nls for j in range(539) if abs(i-j)>10])
    manualhits=np.linalg.norm(x[0,pairs[:,0]]-x[0,pairs[:,1]],axis=1)<.8
    assert np.isclose(manualhits.mean(),df['NLS152_157_distal_pair_fraction'].iloc[0])
    assert np.isclose(len(np.unique(pairs[manualhits,0]))/len(nls),df['NLS152_157_to_distal_contact_fraction'].iloc[0])
    cv=[convergence_row('fusion',o,r,[ret],[1],read_json(root/'FROZEN_SIMULATION_PROTOCOL.json')) for o,r in roles.items()]
    assert all(c['accepted_for_interpretation'] is False for c in cv)
    pd.DataFrame(cv).to_csv(out/'pilot_not_formal_convergence.tsv',sep='\t',index=False)
    pd.DataFrame(domains).to_csv(out/'pilot_forcefield_domains.tsv',sep='\t',index=False)
    result=dict(status='PASS_ENGINEERING_ONLY',version=VERSION,utc=utc(),pilot_frames=50,retained_frames=40,formal_trajectory_count=0,formal_scientific_acceptance=False,core_reference_self_RMSD_nm=self_rmsd,core_reference_rigid_transform_RMSD_nm=rigid_rmsd,core_native_contact_self_fraction=float(nq[0]),core_native_pair_count=len(npairs),pilot_core_RMSD_nm_range=[float(df['QC_common_core_Kabsch_RMSD_nm'].min()),float(df['QC_common_core_Kabsch_RMSD_nm'].max())],pilot_core_native_contact_fraction_range=[float(df['QC_common_core_native_contact_fraction'].min()),float(df['QC_common_core_native_contact_fraction'].max())],pilot_centroid_distance_nm_range=[float(df['NPM1_to_tail_centroid_distance_nm'].min()),float(df['NPM1_to_tail_centroid_distance_nm'].max())],snapshot_guard_rejection_checks=guard_checks,checks=['completed DCD/checkpoint/system hashes','initial COM units vs PDB and CIF','frame and bead counts','Kabsch translation/rotation invariance','native contact self fraction','centroid direct computation on actual first frame','contact direct computation on actual first frame','constant ESS/Rhat indeterminate','single pilot cannot pass three-trajectory convergence'],trajectory=q,script_sha256=sha(Path(__file__)))
    (out/'PILOT_READOUT_ACCEPTANCE.json').write_text(json.dumps(result,indent=2));return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--method',choices=['harmonic','go','all'],default='harmonic');parser.add_argument('--pilot-only',action='store_true');parser.add_argument('--allow-incomplete',action='store_true');args=parser.parse_args()
    if args.pilot_only:result=validate_pilot()
    else:result={m:analyze(m,allow_incomplete=args.allow_incomplete) for m in (['harmonic','go'] if args.method=='all' else [args.method])}
    print(json.dumps(result,indent=2),flush=True)
