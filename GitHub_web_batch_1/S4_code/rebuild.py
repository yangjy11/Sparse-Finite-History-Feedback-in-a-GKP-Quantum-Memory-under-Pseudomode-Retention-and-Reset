"""Verify official evidence and regenerate the source tables for the SRGS manuscript."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'S3_numerical_checks/results_cavity_recovered'
METHODS = {'taas':'SRGS', 'taas_history_zero':'history-zeroed SRGS',
           'taas_mf':'restricted-feature auxiliary', 'standard_sbs':'sBs',
           'no_qec_same_time':'no QEC'}
AXES = {'X':('plus','minus'), 'Y':('plus_i','minus_i'), 'Z':('zero','one')}
QS = (0.75, 0.80, 0.85)
ENVS = ('retained', 'reset')
PUBLISHED = ('taas', 'standard_sbs', 'taas_history_zero', 'no_qec_same_time')
GRID = [0.0] + [1.6 + 4.9*h for h in range(76)]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(file):
    return json.loads(file.read_bytes())


def write_csv(file, rows):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def crossing(times, values, threshold):
    for i, value in enumerate(values):
        if value < threshold:
            if i == 0:
                return times[0]
            previous = values[i-1]
            return times[i-1] + (times[i] - times[i-1]) * (previous-threshold) / (previous-value)
    return None


def evaluate_table(file):
    d = read(file)
    rows = d['rows']
    times = [row['time'] for row in rows]
    require([row['half_round'] for row in rows] == list(range(77))
            and all(abs(a-b) <= 1e-9 for a,b in zip(times, GRID)), f'Invalid time grid at {file}')
    fidelities = [row['entanglement_fidelity'] for row in rows]
    area = sum((fidelities[i] + fidelities[i-2]) * (times[i]-times[i-2])/2
               for i in range(2,77,2)) / times[-1]
    require(abs(d['summary']['final_entanglement_fidelity'] - fidelities[-1]) <= 1e-12
            and abs(d['summary']['process_fidelity_time_area'] - area) <= 1e-12,
            f'Summary mismatch at {file}')
    return d, times, fidelities, area


def collect(results):
    report = read(results/'FAST_VALIDATION_ACCEPTED.json')
    require(report['numerical_acceptance_passed'] is True, 'Missing numerical acceptance')
    require(len(report['metrics']) == len(report['audits']) == 22, 'Expected 22 audited cases')
    catalog = {}
    for path in sorted((results/'cases').rglob('COMPLETE.json')):
        mark = read(path)
        require(mark['all_passed'] is True, f'Unaccepted setting at {path}')
        for name in ('evaluation.json','snapshots.json'):
            require(hashlib.sha256(path.with_name(name).read_bytes()).hexdigest() == mark['hashes'][name],
                    f'Hash mismatch for {path.with_name(name)}')
        case = tuple(path.relative_to(results/'cases').parts[:3])
        catalog[case] = path.with_name('evaluation.json')
    require(len(catalog) == 138, 'Expected 138 completed settings')
    cases = {}
    audits = {(r['environment'],r['case']):r for r in report['audits']}
    for record in report['metrics']:
        env, case = record['environment'], record['case']
        audit = audits[env,case]
        require(audit['passed'] and read(results/'audit'/env/f'{case}.json') == audit, f'Audit mismatch at {env}/{case}')
        approved = {}
        for setting, (n,p,q) in audit['settings'].items():
            approved[setting] = (n,p,q,catalog[env,case,f'N{n}_P{p}_Q{q}_S2'])
        for check in audit['checks']:
            if 'samples' in check:
                n,p,q,_ = approved[check['setting']]
                require((env,case,f"N{n}_P{p}_Q{q}_S{check['samples']}") in catalog,
                        f"Missing diagnostic sample for {env}/{case}")
        cases[env,case] = (record,audit,approved)
    return cases, catalog


def policy_tables(root, out):
    configurations, terms, readout_dictionary = [], [], []
    for entry in range(61):
        if entry == 0:
            readout_dictionary.append(dict(entry_id=0, action_coordinate='', feature='inactive', physical_coordinate=''))
            continue
        j,i = divmod(entry-1,15)
        coordinates = (['nu']+[f'phi_{k}' for k in range(1,5)]+[f'theta_{k}' for k in range(1,5)]
                       +[f'Re_beta_{k}' for k in range(1,4)]+[f'Im_beta_{k}' for k in range(1,4)])
        readout_dictionary.append(dict(entry_id=entry,action_coordinate=i,
                                       feature=('bias','m_h','m_h_minus_1','m_h_minus_2')[j],
                                       physical_coordinate=coordinates[i]))
    for env in ENVS:
        folder = root/'S1_policies'/env
        frozen = read(folder/'all_frozen_before_test.json')
        source_hash = read(folder/'freeze_complete.json')['frozen_sha256']
        canonical = json.dumps(frozen,sort_keys=True,separators=(',',':')).encode()
        require(hashlib.sha256(canonical).hexdigest()==source_hash,f'Freeze hash mismatch: {env}')
        with (folder/'search_budget.csv').open(encoding='utf-8-sig',newline='') as stream:
            budget = {int(r['outer_seed']):r for r in csv.DictReader(stream) if r['method']=='taas'}
        require(set(budget)=={2,24,52},f'Search seeds mismatch: {env}')
        final = read(root/'S3_numerical_checks/results_cavity_recovered'/env/'policies.json')
        for item in frozen:
            if item['method']!='taas':
                continue
            seed = item['outer_seed']
            require(all(int(budget[seed][k])==v for k,v in
                        [('structures',24),('training_requests',336),('validation_points',312)]),
                    f'Search budget mismatch: {env}/{seed}')
            mask = next(p for p in final if p['method']=='taas_history_zero' and p['outer_seed']==seed)
            ids, weights = item['architecture'], item['params']
            require(mask['architecture']==ids and mask['params']==[w if i<=30 else 0.0 for i,w in zip(ids,weights)],
                    f'Mask mismatch: {env}/{seed}')
            configurations.append(dict(environment=env,seed=seed,entry_ids=json.dumps(ids),raw_weights=json.dumps(weights),
                                       Fe_search=item['validation_summary']['final_entanglement_fidelity'],
                                       unique_structures=24,training_requests=336,archived_points=312))
            for order, (entry,w) in enumerate(zip(ids,weights),1):
                term=readout_dictionary[entry]
                scale=1 if term['action_coordinate']==0 else 2
                terms.append(dict(environment=env,seed=seed,order=order,**term,raw_weight=w,
                                  action_coefficient=.03*w,physical_coefficient=scale*.03*w,
                                  history_zeroed_weight=mask['params'][order-1]))
    write_csv(out/'table_III_frozen_srgs.csv',configurations)
    write_csv(out/'policy_terms.csv',terms)
    write_csv(out/'readout_dictionary.csv',readout_dictionary)


def difference(a,b):
    return max(abs(x-y) for x,y in zip(a,b))


def tni(row):
    s = row['six_state_code_population']
    radius = math.hypot(*((s[a]-s[b])/2 for a,b in AXES.values()))
    return max(0.0, (row['mean_code_population']-1+radius)/2)


def numerical_tables(results,out,cases,catalog):
    cutoffs, physicality, curves, all_metrics, encodings = [], [], [], [], {}
    for env,case in cases:
        record,audit,approved = cases[env,case]
        base,grid,f,area = evaluate_table(approved['main'][3])
        require(abs(record['Fe_H']-f[-1])<=1e-12 and abs(record['Ae_H']-area)<=1e-12,f'Final report mismatch: {env}/{case}')
        leakage = [r['true_leakage'] for r in base['rows']]
        main_t = crossing(grid,f,.8)
        for setting,(n,p,q,file) in approved.items():
            data,t,fe,ae = (base,grid,f,area) if setting=='main' else evaluate_table(file)
            require(t==grid, f'Grid mismatch at {file}')
            threshold = crossing(t,fe,.8)
            row = dict(environment=env,case=case,method=record['method'],seed=record['seed'],
                       setting=setting,N_C=n,N_P=p,partitions=q,Fe_H=fe[-1],Ae_H=ae,T_Fe_080=threshold,
                       abs_d_Fe_H=abs(fe[-1]-f[-1]),abs_d_Ae_H=abs(ae-area),max_abs_d_Fe=difference(f,fe),
                       max_abs_d_leakage=difference(leakage,[v['true_leakage'] for v in data['rows']]),
                       d_T_Fe_080=threshold-main_t if threshold is not None and main_t is not None else None,
                       source=file.relative_to(results).as_posix())
            if setting!='main':
                check=next(v for v in audit['checks'] if v['setting']==setting and 'samples' not in v)
                keys={'Fe_H_abs_difference':'abs_d_Fe_H','Ae_H_abs_difference':'abs_d_Ae_H',
                      'max_Fe_curve_difference':'max_abs_d_Fe','max_leakage_curve_difference':'max_abs_d_leakage'}
                require(all(abs(row[label]-check['differences'][key]) <= 1e-12 for key,label in keys.items()),
                        f'Audit differences mismatch: {file}')
            cutoffs.append(row)
        for setting in ('main','cavity'):
            selection=approved[setting]
            item=base if setting=='main' else read(selection[3])
            encodings.setdefault(str(selection[0]),item['encoding'])
            if (env,case,setting)==('retained','standard_sbs','main'):
                encodings['320']=item['encoding']
        ax = {axis:[(r['six_state_fidelities_unconditional'][u]+r['six_state_fidelities_unconditional'][v])/2
                    for r in base['rows']] for axis,(u,v) in AXES.items()}
        all_metrics.append({**record,'T_Fe_075':crossing(grid,f,.75),'T_Fe_080':main_t,'T_Fe_085':crossing(grid,f,.85),
                            **{f'F_{a}_H':y[-1] for a,y in ax.items()},
                            **{f'T_{a}_080':crossing(grid,y,.8) for a,y in ax.items()},
                            'T_F6_080_complete_cycle_grid':crossing(grid[::2],[r['average_fidelity_unconditional'] for r in base['rows'][::2]],.8)})
        for i,row in enumerate(base['rows']):
            ps=row['six_state_code_population']
            require(abs(fmean(ps.values())-row['mean_code_population'])<1e-12 and
                    abs(row['average_fidelity_unconditional']-(2*f[i]+row['mean_code_population'])/3)<1e-12,
                    f'Fidelity identity mismatch: {env}/{case}/{i}')
            physicality.append(dict(environment=env,case=case,half_round=i,time=grid[i],
                                    Jflag_trace=row['choi_trace'],Jflag_hermiticity_residual=row['choi_hermiticity_error'],
                                    Jflag_min_eigenvalue=row['choi_min_eigenvalue'],
                                    Jflag_TP_Frobenius=row['trace_preservation_error_frobenius'],
                                    Jcode_TNI_from_populations=tni(row),
                                    RCP_PSD_checked=row['joint_psd_eigendecomposition_performed']))
            curves.append(dict(environment=env,case=case,method=record['method'],seed=record['seed'],
                               half_round=i,time=grid[i],Fe=f[i],F6=row['average_fidelity_unconditional'],
                               p_code=row['mean_code_population'],leakage=row['true_leakage'],
                               **{f'F_{a}':y[i] for a,y in ax.items()},
                               **{f'F_{name}':v for name,v in row['six_state_fidelities_unconditional'].items()},
                               **{f'p_{name}':v for name,v in ps.items()}))
    write_csv(out/'appendix_D_cutoff_settings.csv',cutoffs)
    write_csv(out/'appendix_D_choi_diagnostics.csv',physicality)
    def lookup(env,case,setting):
        return next(r for r in cutoffs if (r['environment'],r['case'],r['setting'])==(env,case,setting))
    sbs = lookup('retained','standard_sbs','cavity')
    write_csv(out/'table_V_retained_sbs.csv',[sbs])
    seed24 = [lookup('reset',m,s) for m in ('taas_24','taas_history_zero_24')
              for s in ('main','cavity','bath','corner','partition')]
    write_csv(out/'table_VI_reset_seed24.csv',seed24)
    write_csv(out/'appendix_D_seed24_paired_convergence.csv',
              [dict(setting=a['setting'],full_minus_masked_Tq=a['T_Fe_080']-b['T_Fe_080'],
                    difference_from_main=a['d_T_Fe_080']-b['d_T_Fe_080'])
               for a,b in zip(seed24[:5],seed24[5:])])
    audited_settings = []
    for (env,case,setting),file in catalog.items():
        complete=read(file.with_name('COMPLETE.json'))
        audited_settings.append(dict(environment=env,case=case,setting=setting,all_passed=complete['all_passed'],
                                     max_cavity_top4=complete['max_cavity_top4'],max_bath_top1=complete['max_bath_top1'],
                                     evaluation_sha256=complete['hashes']['evaluation.json'],
                                     snapshots_sha256=complete['hashes']['snapshots.json']))
    write_csv(out/'appendix_D_complete_settings.csv',audited_settings)
    (out/'appendix_A_encoding.json').write_text(json.dumps(encodings,indent=2)+'\n',encoding='utf-8')
    min_flag=min(r['Jflag_min_eigenvalue'] for r in physicality)
    max_tni=max(r['Jcode_TNI_from_populations'] for r in physicality)
    after_t0=max(r['Jcode_TNI_from_populations'] for r in physicality if r['half_round']!=0)
    require(abs(min_flag-(-1.69e-16))<5e-19 and after_t0==0,'Paper-level Choi diagnostics mismatch')
    print(f'Main settings: 22 x 77 observations. Flagged Choi minimum {min_flag:.7g}.')
    print(f'Population-based TNI residual maximum {max_tni:.7g}; after the initial point {after_t0:.7g}.')
    return curves, all_metrics


def figure_tables(out,curves,metrics):
    main = [r for r in metrics if r['method'] in PUBLISHED]
    selected = [r for r in curves if r['method'] in PUBLISHED]
    write_csv(out/'main_curves_by_case.csv',selected)
    write_csv(out/'main_metrics_by_case.csv',main)
    fig2,fig3,fig4,paired = [],[],[],[]
    for env in ENVS:
        m2 = []
        for i,t in enumerate(GRID):
            row=dict(environment=env,half_round=i,time=t)
            for method in PUBLISHED:
                values=[r['Fe'] for r in selected if r['environment']==env and r['method']==method and r['half_round']==i]
                row[method+'_mean']=fmean(values)
                row[method+'_SD']=stdev(values) if len(values)>1 else None
            row.update(range_min=min(row[m+'_mean'] for m in PUBLISHED),range_max=max(row[m+'_mean'] for m in PUBLISHED))
            m2.append(row)
        fig2.extend(m2)
        for method in PUBLISHED:
            group = [r for r in main if r['environment']==env and r['method']==method]
            require(len(group)==(3 if method in ('taas','taas_history_zero') else 1),f'Figure case count: {env}/{method}')
            for q in QS:
                values=[r[f'T_Fe_{round(q*100):03}'] for r in group]
                require(all(v is not None for v in values),'Unexpected censored figure 3 crossing')
                fig3.append(dict(environment=env,method=method,n=len(values),threshold=q,mean_T=fmean(values),
                                 sd_T=stdev(values) if len(values)>1 else None))
            for axis in AXES:
                fig4.append(dict(environment=env,method=method,axis=axis,n=len(group),
                                 mean_F_H=fmean(r[f'F_{axis}_H'] for r in group),
                                 mean_T_080=fmean(r[f'T_{axis}_080'] for r in group)))
        for seed in (2,24,52):
            for threshold in QS:
                key=f'T_Fe_{round(threshold*100):03}'
                values={r['method']:r[key] for r in main if r['environment']==env and r['seed'] in (seed,None)}
                full=values['taas']
                paired.append(dict(environment=env,seed=seed,q=threshold,SRGS=full,history_zeroed=values['taas_history_zero'],
                                   fixed_sBs=values['standard_sbs'],no_QEC=values['no_qec_same_time'],
                                   SRGS_minus_masked=full-values['taas_history_zero'],
                                   gain_over_sBs_percent=100*(full/values['standard_sbs']-1),
                                   ratio_to_no_QEC=full/values['no_qec_same_time']))
    summary=[]
    for env in ENVS:
        for threshold in QS:
            cases=[r for r in paired if (r['environment'],r['q'])==(env,threshold)]
            row=dict(environment=env,q=threshold,n=len(cases))
            for field in ('SRGS_minus_masked','gain_over_sBs_percent','ratio_to_no_QEC'):
                vals=[r[field] for r in cases]
                row[f'{field}_mean']=fmean(vals)
                row[f'{field}_sd']=stdev(vals)
            summary.append(row)
    for name,rows in [('figure_2_entanglement_curves',fig2),('figure_3_threshold_times',fig3),
                      ('figure_4_axis_metrics',fig4),('table_II_q080', [r for r in fig3 if r['threshold']==.8]),
                      ('table_IV_q080_paired',[r for r in paired if r['q']==.8]),
                      ('paired_threshold_effects',paired),('paired_effect_summary',summary)]:
        write_csv(out/(name+'.csv'),rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    cases,catalog=collect(RESULTS)
    policy_tables(ROOT,args.out/'S1_policies')
    curves,metrics=numerical_tables(RESULTS,args.out/'S3_numerical_checks',cases,catalog)
    figure_tables(args.out/'S2_figure_data',curves,metrics)
    print('Verified 138 evaluation/snapshot hash pairs and rebuilt the figure and appendix tables.')


if __name__=='__main__':
    main()

