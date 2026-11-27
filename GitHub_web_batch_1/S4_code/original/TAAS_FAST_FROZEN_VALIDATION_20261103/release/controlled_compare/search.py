"""One evaluator, trainer and TAAS sampler implementation for both dictionaries."""
import hashlib
import time
from pathlib import Path
import numpy as np
from nm_taas_s4.memory.pipeline import seed_for, write_json, fingerprint, source_manifest
from nm_taas_s4.lifetime.engine import LifetimeConfig
from nm_taas_s4.lifetime.objective import PROFILE, DEFINITION, objective_values, select_candidate
from nm_taas_s4.search.gqf_hardware_taas import (
    GQFTAASFullSampler, GQFTAASConfig, _archive_row, UniqueArchitectureBudgetExhausted)
from .model import CoordinatePolicy, CoordinateSBSEngine, CoordinateSpace, FEATURE_NAMES, METHOD_MAX_ID
from .physics import make_engine
from nm_taas_s4.memory.gpu_runtime import execution_contract


class Evaluator:
    def __init__(self, config, method, outer_seed, folder):
        self.config = config
        self.method, self.outer_seed, self.folder = method, outer_seed, Path(folder)
        self.engine = make_engine(config['memory'])
        self.folder.mkdir(parents=True,exist_ok=True)
        identity = {'config':config,'method':method,'outer_seed':outer_seed,'execution':execution_contract(),
                    'source_sha256':fingerprint(source_manifest())}
        identity_path = self.folder/'evaluator_contract.json'
        if identity_path.exists():
            import json
            if json.loads(identity_path.read_text(encoding='utf-8')) != identity:
                raise ValueError('training cache/resume physics or source contract changed')
        else:
            if list(self.folder.glob('candidates/*.json')):
                raise ValueError('legacy candidate cache has no validated physics contract')
            write_json(identity_path,identity)
        self.cache = {}
        self.ledger = {'channel_evaluations': 0, 'cache_hits': 0, 'evaluation_requests': 0}

    def evaluate(self, ids, params, stage='training'):
        if any(i > METHOD_MAX_ID[self.method] for i in ids):
            raise ValueError('feature outside method dictionary')
        policy = CoordinatePolicy(tuple(ids), tuple(params), self.config['max_action'], self.config['feature_scale'])
        active = [(int(i), float(w)) for i,w in zip(ids, params) if i and w != 0]
        key = fingerprint(active)
        self.ledger['evaluation_requests'] += 1
        if key not in self.cache:
            seed = seed_for(self.outer_seed, {'training':14011,'validation':24019}[stage])
            result = self.engine.evaluate(policy, seed=seed, store_choi=False)
            self.cache[key] = {'summary': result['summary'], 'rows': result['rows']}
            self.ledger['channel_evaluations'] += 1
        else:
            self.ledger['cache_hits'] += 1
        result = self.cache[key]
        return {'score': objective_values(result['summary'])['Fe_H'], 'summary': result['summary'],
            'history': {'mean_process_curve': result['rows']}}

    def train(self, arch):
        ids, cfg = arch.to_list(), self.config['trainer']
        rng = np.random.default_rng(seed_for(self.outer_seed,
            int(hashlib.sha256(bytes(ids)).hexdigest()[:8],16),3301))
        theta = np.zeros(len(ids)); best_params = theta.copy()
        best = self.evaluate(ids, theta)
        logs = [{'generation': -1, 'params': theta.tolist(), 'score': best['score'],
                 **objective_values(best['summary'])}]
        count = 1
        for generation in range(cfg['episodes']):
            perturb, scores = [], []
            for _ in range(cfg['population']//2):
                eps = rng.normal(size=len(ids))
                for sign in (1., -1.):
                    params = np.clip(theta+sign*cfg['sigma']*eps,-3,3)
                    result = self.evaluate(ids,params); count += 1
                    perturb.append(sign*eps); scores.append(result['score'])
                    logs.append({'generation': generation, 'params': params.tolist(),
                        'score': result['score'], **objective_values(result['summary'])})
                    if result['score'] > best['score']:
                        best, best_params = result, params.copy()
            std = np.std(scores)
            if std > 1e-12:
                z = (np.asarray(scores)-np.mean(scores))/(std+1e-12)
                theta = np.clip(theta+cfg['learning_rate']*np.mean(
                    np.asarray(perturb)*z[:,None],axis=0)/cfg['sigma'],-3,3)
        best = self.evaluate(ids,best_params); count += 1
        return {'params':best_params.tolist(), 'score':best['score'], 'summary':best['summary'],
            'history':best['history'], 'logs':logs, 'rewards':[], 'parameter_evaluations':count,
            'costs':{'depth':len(ids),'active_blocks':sum(i!=0 for i in ids),'parameter_count':len(ids)},
            'controller_information':'observed measurement signs only',
            'history_semantics':'offline exact channel curve, unavailable to controller',
            'objective_profile':PROFILE, 'objective_definition':DEFINITION}


class Runner(GQFTAASFullSampler):
    def __init__(self, config, method, outer_seed, folder):
        self.settings, self.method, self.outer_seed = config, method, outer_seed
        self.folder = Path(folder); self.folder.mkdir(parents=True,exist_ok=True)
        self.evaluator = Evaluator(config,method,outer_seed,self.folder)
        s = config['search']
        space = CoordinateSpace(method,tuple(s['depth_range']),seed_for(outer_seed,1001))
        # Equal exploration mass, rather than unequal K*p_min as K changes.
        floor = s['uniform_mixture_mass']/len(space.allowed_blocks)
        super().__init__(space,None,GQFTAASConfig(rounds=s['rounds'],batch_size=s['batch_size'],
            top_k=s['top_k'],warmup_rounds=0,seed=seed_for(outer_seed,1005),
            max_unique_architectures=s['unique_architecture_budget'],
            probability_floor_semantics='normalized_mixture',min_prob=floor))

    def evaluate_architecture(self, arch, round_idx):
        key = self.search_space.encode(arch)
        if key in self.archive:
            return self.archive[key]
        if self.budget_exhausted():
            raise UniqueArchitectureBudgetExhausted('equal structure budget exhausted')
        path = self.folder/'candidates'/f'{key}.json'
        if path.exists():
            import json
            row = json.loads(path.read_text(encoding='utf-8'))
            if row['arch'] != arch.to_list() or row['round'] != round_idx:
                raise ValueError('resume proposal order differs')
            # Resume requires all explored points for unchanged validation.
            for item in row['validation_points']:
                active = [(int(i),float(w)) for i,w in zip(row['arch'],item['params']) if i and w!=0]
                self.evaluator.cache[fingerprint(active)] = {'summary':item['summary'], 'rows':[]}
        else:
            start = time.perf_counter()
            trained = self.evaluator.train(arch)
            row = _archive_row(arch,self.search_space.readable(arch),trained,round_idx,self.outer_seed)
            points = []
            for params in dict.fromkeys(tuple(p['params']) for p in trained['logs']):
                result = self.evaluator.evaluate(arch.to_list(),params,'validation')
                points.append({'params':list(params),'summary':result['summary'],
                               **objective_values(result['summary'])})
            row.update(parameter_evaluations=trained['parameter_evaluations'],
                validation_points=points, seconds=time.perf_counter()-start)
            write_json(path,row)
        self.archive[key] = row
        write_json(self.folder/'progress.json',{'completed_structures':len(self.archive),
            'budget':self.config.max_unique_architectures,'last_structure':key,
            'best_Fe_H':max(r['score'] for r in self.archive.values()),
            'ledger':self.evaluator.ledger,'updated_unix':time.time()})
        print(f"SEARCH {self.method} seed={self.outer_seed} structures={len(self.archive)}/"
              f"{self.config.max_unique_architectures} Fe={row['score']:.8f}",flush=True)
        return row

    def run(self):
        result = super().run()
        assert len(result['archive']) == self.config.max_unique_architectures
        result['evaluation_order'] = [r['arch_id'] for r in self.archive.values()]
        result['block_names'] = {str(i):FEATURE_NAMES[i] for i in self.search_space.allowed_blocks}
        result['method'] = self.method
        result['ledger_this_invocation'] = self.evaluator.ledger
        validation = [dict(p,arch=row['arch']) for row in self.archive.values() for p in row['validation_points']]
        chosen = select_candidate(validation)
        result['frozen'] = {'method':self.method,'outer_seed':self.outer_seed,
            'architecture':chosen['arch'],'params':chosen['params'],
            'validation_summary':chosen['summary'],'selection':DEFINITION,
            'frozen_unix':time.time(),'selected_at_N':self.settings['memory']['N'],
            'objective_profile':PROFILE}
        result['validation'] = validation
        return result
