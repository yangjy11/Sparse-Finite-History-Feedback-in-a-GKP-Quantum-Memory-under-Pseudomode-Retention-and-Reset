"""Four-method wiring/physics smoke; deliberately not a performance experiment."""
import argparse
import copy
import json
from pathlib import Path
from nm_taas_s4.memory.pipeline import write_json,source_manifest
from nm_taas_s4.lifetime.objective import objective_values
from .run import validate,bound,preflight
from .physics import make_engine
from .model import CoordinatePolicy


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/controlled_pseudomode_full24.json')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    original=json.loads(Path(args.config).read_text(encoding='utf-8'));validate(original)
    cfg=copy.deepcopy(original)
    cfg['memory'].update(N=8,pseudomode_fock_dim=3,half_rounds=6)
    cfg['test_memory'].update(N=12,pseudomode_fock_dim=4,half_rounds=6)
    folder=Path(args.output).resolve();folder.mkdir(parents=True,exist_ok=True)
    contract={'scope':'integration_smoke_only; hand-specified nonoptimized probe policies',
              'config':cfg,'source_manifest':source_manifest(),'formal_performance_evidence':False}
    bound(folder/'smoke_contract.json',contract)
    flight=preflight(cfg,folder,contract)
    cases={}
    for name,ids,weights in (
        ('taas',(15,16,31,46),(.4,.1,.1,-.1)),
        ('taas_mf',(15,16),(.4,.1)),
        ('no_qec_same_time',(0,),(0.,))):
        result=make_engine(cfg['test_memory']).evaluate(CoordinatePolicy(ids,weights),
                                                       no_qec=name=='no_qec_same_time')
        cases[name]=result
    cases['standard_sbs']=json.loads((folder/'preflight/standard_sbs_N12.json').read_text(encoding='utf-8'))
    for name,result in cases.items():
        assert result['environment']['bath_retained_between_half_rounds']
        assert len(result['rows'])==7
        assert result['rows'][-1]['time']==26.1
        assert 0<=objective_values(result['summary'])['Fe_H']<=1
        write_json(folder/(name+'.json'),result)
    report={'completed':True,'cases':list(cases),'N':12,'pseudomode_fock_dim':4,'half_rounds':6,
        'scope':'route and physicality checks; policies not trained; not an algorithm ranking',
        'all_cases_same_environment':True,'formal_convergence_acceptance':False,
        'independent_environment_memory_witness':flight['environment_diagnostics']['nonmarkovian_memory_witness_passed']}
    write_json(folder/'COMPLETED.json',report)
    print(json.dumps(report))


if __name__=='__main__':
    main()
