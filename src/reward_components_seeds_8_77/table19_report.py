"""Raw reward-ablation summaries; sample SD is across seeds, not across maps."""
from __future__ import annotations
from pathlib import Path
import statistics
from collections import Counter
from table19_common import PACKAGE, read, rows, require, write_csv, write


def num(x):
    return float(x) if x not in ('', None) else None


def domain_summary(rr, case, seed, source):
    rr = [r for r in rr if r['source'] == source]
    require(len(rr) == (720 if source=='synthetic' else 500), 'Domain cardinality mismatch.')
    complete = lambda r:str(r['is_success']).lower() in ('true','1','1.0')
    good = [r for r in rr if complete(r)]
    avg = lambda values:sum(values)/len(values) if values else None
    t_values, lw_values = [], []
    for r in rr:
        t = num(r['mission_time_sec'])
        tau = int(r['max_steps']) * num(r['time_turn_sec'])
        t_values.append(t if complete(r) else tau)
        if complete(r):
            lw = num(r['priority_weighted_first_visit_latency_sec'])
        elif 'fixed_cap_weighted_first_visit_latency_sec' in r:
            lw = num(r['fixed_cap_weighted_first_visit_latency_sec'])
        else:
            lw = num(r['censored_weighted_waiting_time_sec']) + (tau-t) * (
                num(r['remaining_priority_mass']) / num(r['total_priority_mass']))
        lw_values.append(lw)
    return dict(case=case, seed=seed, source=source, stage='Raw', n_maps=len(rr), n_success=len(good),
        success_rate=len(good)/len(rr), T_dagger=avg(t_values), Lw_tilde=avg(lw_values),
        J_beta05=avg([.5*(a+b) for a,b in zip(t_values,lw_values)]),
        success_T=avg([num(r['mission_time_sec']) for r in good]),
        success_Lw=avg([num(r['priority_weighted_first_visit_latency_sec']) for r in good]))


def build_report(plan):
    previous = rows(PACKAGE/'provenance/seed42_raw_per_map.csv')
    per_seed = []
    full = rows(PACKAGE/'provenance/FULL_raw_per_map.csv')
    for seed in (8,42,77):
        for source in ('synthetic','osm'):
            selected = [r for r in full if int(r['train_seed'])==seed and r['source']==source]
            require(len(selected)==(720 if source=='synthetic' else 500), 'FULL Raw cardinality mismatch.')
            good = [r for r in selected if str(r['is_success']).lower() in ('true','1','1.0')]
            avg=lambda values:sum(values)/len(values) if values else None
            per_seed.append(dict(case='FULL',seed=seed,source=source,stage='Raw',n_maps=len(selected),
                n_success=len(good),success_rate=len(good)/len(selected),
                T_dagger=avg([float(r['Tdagger_sec']) for r in selected]),
                Lw_tilde=avg([float(r['Ltilde_sec']) for r in selected]),
                J_beta05=avg([float(r['Jdagger_sec']) for r in selected]),
                success_T=avg([float(r['T_sec']) for r in good]),
                success_Lw=avg([float(r['Lw_sec']) for r in good])))
    for case in ('NTERM','NCOV'):
        selected = [r for r in previous if r['case'] == case]
        require(len(selected)==1220 and all(int(r['checkpoint_step'])==40001536 for r in selected),
                'Seed42 reference is not the final fixed40M Test.')
        for source in ('synthetic','osm'):
            per_seed.append(domain_summary(selected,case,42,source))
    for job in plan['jobs']:
        folder = Path(job['job_dir'])
        if (folder/'evaluation_test_result.json').is_file():
            receipt = read(folder/'evaluation_test_result.json')
            require(receipt.get('state')=='completed' and receipt.get('stage')=='Raw', 'Wrong final Raw receipt.')
            rr = rows(folder/'evaluation/test/raw_per_map.csv')
            for source in ('synthetic','osm'):
                per_seed.append(domain_summary(rr,job['case'],job['seed'],source))
    groups = []
    for case in ('FULL','NTERM','NCOV'):
        for source in ('synthetic','osm'):
            selected = [r for r in per_seed if r['case']==case and r['source']==source]
            seeds = sorted(r['seed'] for r in selected)
            row = dict(case=case, source=source, stage='Raw', seeds='/'.join(map(str,seeds)),
                n_seeds=len(seeds), publication_status='three_seed_complete' if seeds==[8,42,77]
                else 'seed42_single_seed_exploratory_until_all_three_complete')
            # Do not present a misleading two-seed mean as the planned result.
            if seeds==[8,42,77]:
                for field in ('success_rate','T_dagger','Lw_tilde','J_beta05'):
                    values=[r[field] for r in selected]
                    row[field+'_mean']=statistics.mean(values)
                    row[field+'_sample_sd']=statistics.stdev(values)
            groups.append(row)
    out=Path(plan['output_root'])
    write_csv(out/'table19_raw_by_seed.csv',per_seed)
    write_csv(out/'table19_raw_three_seed_summary.csv',groups)
    write(out/'table19_reporting_notes.json',dict(
        all_map_metrics='T_dagger and Lw_tilde include failures at native H5 fixed cap; completed-only values are separate.',
        sample_sd='Across seed-level means, ddof=1, only after seeds8/42/77 all finish.',
        single_seed_fallback='If four new jobs are incomplete at manuscript cutoff, retain seed42 Raw exploratory table.',
        full_row='Use MAIN Relaxed FULL seed8/42/77 Raw on identical Test identities; source comparison in provenance/FULL_schedule_comparison.json.',
        refined='Not computed by this package; do not merge Raw ablations with Refined FULL.'))
    return groups
