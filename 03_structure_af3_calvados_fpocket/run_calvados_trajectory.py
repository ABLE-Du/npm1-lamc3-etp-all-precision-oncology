# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

import argparse,json,time,hashlib,datetime
from pathlib import Path
import numpy as np,yaml,openmm
from openmm import app,unit
from calvados import sim,build
import mdtraj as md
parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--steps',type=int,required=True);args=parser.parse_args()
root=Path(__file__).resolve().parent;case=Path(args.run).resolve()
assert root in case.parents
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
config=yaml.safe_load((case/'config.yaml').read_text());components=yaml.safe_load((case/'components.yaml').read_text())
provenance=json.loads((case/'input_provenance.json').read_text());name=provenance['construct'];rep=provenance['replicate']
config['steps']=args.steps
previous=json.loads((case/'completed.json').read_text()) if (case/'completed.json').exists() else None
if (case/'restart.chk').exists():
    if previous is None:raise RuntimeError('Partial run requires checkpoint/trajectory reconciliation before resuming')
    assert previous['checkpoint_sha256']==sha(case/'restart.chk')
    assert previous['trajectory_sha256']==sha(case/f'{name}.dcd')
openmm.Platform.getPlatformByName('CUDA').setPropertyDefaultValue('Precision','mixed')
start=time.monotonic()
driver=sim.Sim(str(case),config,components);driver.build_system()
xml=openmm.XmlSerializer.serialize(driver.system);system_hash=hashlib.sha256(xml.encode()).hexdigest()
(case/'system.xml').write_text(xml)
ident=root/'hamiltonian_identity';ident.mkdir(exist_ok=True)
key=f'{components["defaults"]["restraint_type"]}_{name}.json'
if (ident/key).exists():assert json.loads((ident/key).read_text())['system_sha256']==system_hash,'Hamiltonian differs across replicas'
else:(ident/key).write_text(json.dumps({'system_sha256':system_hash,'first_run':str(case),'reference':components['defaults']['pdb_folder']},indent=2))
if previous is None:
    pos,_=build.geometry_from_pdb(root/'inputs'/f'{name}_rep{rep}'/f'{name}.pdb',use_com=True)
    assert len(pos)==provenance['length']
    pos=pos+np.array(config['box'])/2
    cg=app.PDBxFile(str(driver.cif_cg))
    with Path(driver.cif_cg).open('w') as f:app.PDBxFile.writeFile(cg.topology,pos*unit.nanometer,f)
    (case/'initial_COM_coordinates_nm.npy').write_bytes(b'') if False else None
    np.save(case/'initial_COM_coordinates_nm.npy',pos)
    (case/'initial_CG_topology.cif').write_bytes(Path(driver.cif_cg).read_bytes())
record={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'construct':name,'replicate':rep,'steps_this_segment':args.steps,'previous_total_steps':previous['total_steps'] if previous else 0,'system_sha256':system_hash,'protocol_sha256':sha(root/'FROZEN_SIMULATION_PROTOCOL.json'),'environment_sha256':sha(root/'environment_lock.txt'),'gpu_precision':'mixed','state':'RUNNING'}
(case/'execution.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
driver.simulate()
t=md.load_dcd(str(case/f'{name}.dcd'),top=str(case/'initial_CG_topology.cif'))
total=record['previous_total_steps']+args.steps
assert t.n_frames==total//config['wfreq'],(t.n_frames,total)
assert t.n_atoms==provenance['length'] and np.isfinite(t.xyz).all()
record.update(state='SEGMENT_COMPLETED',total_steps=total,frames=t.n_frames,beads=t.n_atoms,elapsed_seconds=time.monotonic()-start,checkpoint_sha256=sha(case/'restart.chk'),trajectory_sha256=sha(case/f'{name}.dcd'))
record['steps_per_wall_second']=args.steps/record['elapsed_seconds']
(case/'completed.json').write_text(json.dumps(record,indent=2));(case/f'completed_{total:09d}.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record),flush=True)
