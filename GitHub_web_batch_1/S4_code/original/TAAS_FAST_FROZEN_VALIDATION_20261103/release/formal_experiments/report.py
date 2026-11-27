"""Complete-case exports; no selection using the frozen test results."""
import csv
import json
import statistics
from pathlib import Path
import numpy as np
from controlled_compare.run import read
from nm_taas_s4.memory.pipeline import write_json
from nm_taas_s4.lifetime.objective import objective_values
from .workflow import check_frozen,tag,BASELINES,diagnostics

LABELS={'taas':'TAAS','taas_mf':'TAAS-MF','standard_sbs':'Fixed sBs','no_qec_same_time':'No QEC'}


def csv_write(path,rows):
    if not rows:raise ValueError('refuse an empty result table')
    with Path(path).open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def export_report(output):
    output=Path(output);cfg=read(output/'config.json');contract=read(output/'experiment_contract.json')
    frozen=check_frozen(output);expected=[*frozen,*BASELINES]
    if not (output/'MAIN_TEST_COMPLETED.json').exists():raise ValueError('all main tests must complete before reporting')
    cases={tag(p):read(output/'evaluation'/(tag(p)+'.json')) for p in expected}
    records=[];curves=[]
    for name,case in cases.items():
        result=case['result'];rows=result['rows'];values=objective_values(result['summary'])
        if len(rows)!=cfg['test_memory']['half_rounds']+1:raise ValueError('incomplete Fe curve')
        even=[r for r in rows if r['half_round']%2==0]
        t=np.array([r['time'] for r in even]);fe=np.array([r['entanglement_fidelity'] for r in even])
        if abs(values['Fe_H']-fe[-1])>1e-12 or abs(values['Ae_H']-np.trapezoid(fe,t)/t[-1])>1e-12:
            raise ValueError('exported Fe/Ae differs from direct complete-cycle calculation')
        records.append({'case':name,'method':case['method'],'outer_seed':case['outer_seed'],
            **values,'H':float(t[-1]),**diagnostics(result)})
        for row in rows:
            curves.append({'case':name,'method':case['method'],'outer_seed':case['outer_seed'],
                'half_round':row['half_round'],'time':row['time'],'primary_readout':row['half_round']%2==0,
                'Fe':row['entanglement_fidelity'],'true_leakage':row['true_leakage'],
                'cavity_top4':row['fock_top4_population_worst_logical_input'],
                'bath_top1':row['pseudomode_top1_population_worst_logical_input']})
    aggregate=[]
    for method in LABELS:
        group=[r for r in records if r['method']==method]
        expected_count=3 if method in ('taas','taas_mf') else 1
        if len(group)!=expected_count:raise ValueError('incomplete method/seed set')
        row={'method':method,'independent_search_seeds':3 if expected_count==3 else 0}
        for metric in ('Fe_H','Ae_H'):
            values=[r[metric] for r in group]
            row[metric+'_mean']=statistics.mean(values)
            row[metric+'_sd']=statistics.stdev(values) if len(values)>1 else None
        aggregate.append(row)
    pairs=[]
    for seed in cfg['outer_seeds']:
        a=next(r for r in records if r['method']=='taas' and r['outer_seed']==seed)
        b=next(r for r in records if r['method']=='taas_mf' and r['outer_seed']==seed)
        pairs.append({'outer_seed':seed,'TAAS_Fe_H':a['Fe_H'],'MF_Fe_H':b['Fe_H'],
            'TAAS_minus_MF_Fe_H':a['Fe_H']-b['Fe_H'],'TAAS_minus_MF_Ae_H':a['Ae_H']-b['Ae_H']})
    budgets=[]
    for policy in frozen:
        search=read(output/'search'/tag(policy)/'search.json')
        point_count=1+cfg['trainer']['episodes']*cfg['trainer']['population']
        if len(search['archive'])!=24 or len(search['validation'])!=24*point_count:
            raise ValueError('incomplete search/parameter budget')
        budgets.append({'method':policy['method'],'outer_seed':policy['outer_seed'],'structures':24,
            'training_requests':sum(r['parameter_evaluations'] for r in search['archive']),
            'validation_points':len(search['validation']),
            'architecture':policy['architecture'],'params':policy['params']})
    audit=read(output/'AUDIT.json') if (output/'AUDIT.json').exists() else None
    acceptance=bool(audit and audit['numerical_acceptance_passed'])
    diagnostic=read(output/'preflight/environment_memory.json')
    result={'scope':contract['scope'],'config':cfg,'aggregate':aggregate,'paired':pairs,'per_case':records,
        'search_budgets':budgets,'numerical_audit_completed':audit is not None,
        'numerical_acceptance_passed':acceptance,
        'environment_memory_witness_passed':diagnostic['nonmarkovian_memory_witness_passed'],
        'causal_break_distance':diagnostic['fine']['causal_break']['future_trace_distance'],
        'BLP_backflow_detected':diagnostic['BLP_backflow_detected'],
        'n_semantics':'independent search seeds; exact Born sums have no trajectory Monte Carlo error',
        'limitations':'finite truncations, three search seeds, modeling assumptions; no automatic significance claim'}
    write_json(output/'summary.json',result)
    for filename,table in (('per_case.csv',records),('Fe_full_curves.csv',curves),
                            ('method_summary.csv',aggregate),('paired_seeds.csv',pairs),('search_budget.csv',budgets)):
        csv_write(output/filename,table)
    if audit:
        csv_write(output/'cutoff_and_partition_checks.csv',audit['comparisons'])
        csv_write(output/'physicality_and_boundary_checks.csv',audit['physicality_and_tails'])
    lines=['# 实验结果与数值验收','',f"范围：{contract['scope']}；环境重置规则：{cfg['test_memory']['bath_reset']}。",
        f"共同存储时间 H={records[0]['H']}（仿真时间单位）；所有方法使用同一编码、噪声和解码规则。",'',
        f'数值检查完成：{audit is not None}；严格数值验收通过：{acceptance}。',
        '流程完成不等于数值验收通过。未通过时必须保留失败项目；不可放宽阈值或删去不利的种子。','',
        '| 方法 | Fe(H) 均值 ± 搜索种子 SD | Ae(H) 均值 ± 搜索种子 SD |','|---|---:|---:|']
    for r in aggregate:
        f=lambda m:f"{r[m+'_mean']:.9f}"+(f" ± {r[m+'_sd']:.9f}" if r[m+'_sd'] is not None else '')
        lines.append(f"| {LABELS[r['method']]} | {f('Fe_H')} | {f('Ae_H')} |")
    lines+=['','固定基线各计算一次，没有复制为三个伪重复。未进行显著性检验。',
        'Fe 是包含泄漏的无条件纠缠保真度；Ae 是完整周期末 Fe 曲线的归一化时间积分，按实际时间间隔做梯形积分。全部半轮读数另行导出。','',
        f"独立环境记忆见证：{result['environment_memory_witness_passed']}；因果断开未来距离：{result['causal_break_distance']:.9g}；本探针检出 BLP 回流：{result['BLP_backflow_detected']}。",
        '环境记忆见证不是 TAAS 优越性证明；环境刷新也会改变噪声难度。较大联合态没有逐时刻完整 PSD 特征分解，输出保留这一限制。','',
        '原始冻结测试位于 evaluation/；所有预定加维及分段检查位于 audit/；训练结构、参数和验证点位于 search/。']
    if audit:
        failed=[f"{r['case']}/{r['audit']}" for r in audit['comparisons'] if not r['passed']]
        tails=[f"{r['case']}/{r['setting']}" for r in audit['physicality_and_tails'] if not r['boundary_passed']]
        lines+=['',f'过程差异超阈值项目：{failed}。',f'边界占据超阈值项目：{tails}。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    plot_curves(output,cases,pairs,result)
    return result


def plot_curves(output,cases,pairs,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7,
        'axes.labelsize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6.5,
        'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,
        'svg.fonttype':'none','pdf.fonttype':42})
    colors={'taas':'#3A7193','taas_mf':'#B87547','standard_sbs':'#706087','no_qec_same_time':'#666666'}
    styles={'taas':'-','taas_mf':'--','standard_sbs':'-.','no_qec_same_time':':'}
    fig=plt.figure(figsize=(7.20472440945,3.42519685039))
    grid=fig.add_gridspec(1,2,width_ratios=[1.8,1],left=.085,right=.98,bottom=.25,top=.84,wspace=.33)
    ax=fig.add_subplot(grid[0]);bx=fig.add_subplot(grid[1])
    for method in LABELS:
        group=[x for x in cases.values() if x['method']==method]
        times=np.array([r['time'] for r in group[0]['result']['rows']])
        values=np.array([[r['entanglement_fidelity'] for r in x['result']['rows']] for x in group])
        ax.plot(times,values.mean(axis=0),color=colors[method],linestyle=styles[method],lw=1.25,label=LABELS[method])
        if len(group)>1:ax.fill_between(times,values.min(axis=0),values.max(axis=0),color=colors[method],alpha=.13,linewidth=0)
        ax.scatter(times[::2],values.mean(axis=0)[::2],s=4,color=colors[method])
    ax.set(xlabel='Storage time (simulation units)',ylabel=r'Entanglement fidelity $F_e(t)$')
    ax.legend(loc='best',ncol=2,handlelength=2.3)
    differences=[r['TAAS_minus_MF_Fe_H'] for r in pairs]
    bx.axhline(0,color='#666666',lw=.7)
    bx.vlines(range(3),0,differences,color='#BBBBBB',lw=.8)
    for i,value in enumerate(differences):bx.scatter(i,value,s=22,marker=('o','s','^')[i],color=colors['taas'])
    bx.axhline(np.mean(differences),color=colors['taas'],linestyle='--',lw=1,label='Mean difference')
    bx.set_xticks(range(3),[str(r['outer_seed']) for r in pairs])
    bx.set(xlabel='Search seed',ylabel=r'$\Delta F_e(H)$: TAAS $-$ MF',xlim=(-.35,2.35))
    extent=max(max(abs(x) for x in differences)*1.25,1e-8);bx.set_ylim(-extent,extent)
    bx.ticklabel_format(axis='y',style='sci',scilimits=(-3,3),useMathText=True);bx.legend(loc='best',fontsize=6)
    ax.text(-.14,1.06,'a',transform=ax.transAxes,fontweight='bold',fontsize=8)
    bx.text(-.25,1.06,'b',transform=bx.transAxes,fontweight='bold',fontsize=8)
    title='TEST MODE: interface checks only' if summary['scope']=='pipeline_test_only' else 'Frozen formal-protocol evaluations'
    fig.text(.085,.94,title,fontsize=8)
    fig.text(.085,.12,'Three search seeds; shading = full seed range, not a confidence interval.',fontsize=6.5)
    fig.text(.085,.065,f"Numerical acceptance passed: {summary['numerical_acceptance_passed']}. See REPORT.md for limits.",fontsize=6.5)
    fig.savefig(output/'Fe_comparison.svg')
    fig.savefig(output/'Fe_comparison.pdf')
    fig.savefig(output/'Fe_comparison.png',dpi=600);plt.close(fig)


def export_paired_scenarios(root,retained_name='retained',reset_name='reset'):
    root=Path(root)
    retained=read(root/retained_name/'summary.json');reset=read(root/reset_name/'summary.json')
    a,b=retained['config'],reset['config']
    # Enforce matched settings except the explicitly manipulated reset rule.
    from copy import deepcopy
    left,right=deepcopy(a),deepcopy(b)
    for cfg in (left,right):
        for key in ('memory','test_memory'):cfg[key]['bath_reset']='comparison'
    if left!=right:raise ValueError('retained/reset paired reports have unmatched settings')
    records=[]
    for seed in a['outer_seeds']:
        x=next(r for r in retained['paired'] if r['outer_seed']==seed)
        y=next(r for r in reset['paired'] if r['outer_seed']==seed)
        records.append({'outer_seed':seed,'retained_TAAS_minus_MF':x['TAAS_minus_MF_Fe_H'],
            'reset_TAAS_minus_MF':y['TAAS_minus_MF_Fe_H'],
            'difference_of_differences':x['TAAS_minus_MF_Fe_H']-y['TAAS_minus_MF_Fe_H']})
    csv_write(root/'retained_vs_reset_paired.csv',records)
    if retained['scope']!=reset['scope']:raise ValueError('paired scenarios have different experiment scopes')
    write_json(root/'paired_environment_summary.json',{'scope':retained['scope'],'cases':records,
        'both_numerical_audits_passed':retained['numerical_acceptance_passed'] and reset['numerical_acceptance_passed'],
        'interpretation':'paired search-budget comparison; resetting the bath also changes channel difficulty; not proof of quantum-only memory'})
