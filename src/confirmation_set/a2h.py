"""Addendum 2: eight prespecified, paired Table-15 checks.

No trajectory generation; map-level seed means, paired resampling within
pattern, and one Holm family across tiers 4 and 5. Sign-flip p-values use
the exchangeability/symmetry null for paired differences, not a new
randomized experiment. Existing-Test output is explicitly retrospective.
"""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np

PATTERNS = ('checkerboard_sparse', 'uniform_lattice', 'uniform_random')
SEEDS = (8, 42, 77)
METRICS = ('T', 'L')
ADDENDUM2_SHA = 'b3fcf351a0fb84af39b11c2cd69a8df4c9849562749dcfeea7a5a983e7c67ea1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def holm(pvalues):
    """Step-down Holm adjustment, retaining input order."""
    p = np.asarray(pvalues, dtype=float)
    require(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(), 'Invalid p values')
    order = np.argsort(p, kind='stable')
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p)-rank)*p[index]))
        adjusted[index] = running
    return adjusted.tolist()


def paired_bootstrap(values, strata, repeats=10000, seed=20261201):
    values = np.asarray(values, dtype=float)
    require(len(values) == len(strata) and len(values) > 0, 'Empty/misaligned paired sample')
    require(np.isfinite(values).all(), 'Nonfinite paired values')
    groups = defaultdict(list)
    for index, label in enumerate(strata):
        groups[str(label)].append(index)
    rng = np.random.default_rng(seed)
    samples = np.zeros(int(repeats), dtype=float)
    for label in sorted(groups):
        block = values[groups[label]]
        samples += block[rng.integers(0, len(block), size=(repeats, len(block)))].sum(axis=1)
    samples /= len(values)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def paired_signflip(values, repeats=100000, seed=20261201, batch=4096):
    """Two-sided Monte Carlo sign-flip test with the +1 correction."""
    values = np.asarray(values, dtype=float)
    require(values.ndim == 1 and len(values) > 0 and np.isfinite(values).all(), 'Invalid paired vector')
    observed = abs(math.fsum(values))
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, repeats, batch):
        size = min(batch, repeats-start)
        signs = 2*rng.integers(0, 2, size=(size, len(values)), dtype=np.int64)-1
        sums = np.sum(signs*values[None, :], axis=1)
        hits += int(np.count_nonzero(np.abs(sums) >= observed-1e-12))
    return (hits+1)/(repeats+1)


def _success(route):
    return float(route['success']) == 1.0


def _one_group(group, tier, baseline, metric, dataset, subset, boot_repeats, perm_repeats):
    base = np.array([d[baseline][metric] for _, d in group], dtype=float)
    seed_values = {seed: np.array([d['Relaxed-PPO-seed'+str(seed)][metric] for _, d in group], dtype=float) for seed in SEEDS}
    relaxed = np.stack([seed_values[s] for s in SEEDS]).mean(axis=0)
    difference = relaxed-base
    require(np.isfinite(difference).all() and np.all(base > 0), 'Invalid finite baseline score')
    strata = [d['BCD']['pattern'] for _, d in group]
    low, high = paired_bootstrap(difference, strata, boot_repeats)
    mu = float(difference.mean())
    sd = float(difference.std(ddof=1)) if len(difference) > 1 else float('nan')
    dz = mu/sd if sd > 0 else None
    pvalue = paired_signflip(difference, perm_repeats)
    improvements = {s: 100*(float(base.mean())-float(seed_values[s].mean()))/float(base.mean()) for s in SEEDS}
    result = dict(
        analysis='A2h', dataset=dataset, subset=subset, tier=tier,
        baseline=baseline, metric='Lw' if metric == 'L' else metric,
        left='Relaxed_mean_of_seed8_42_77', right=baseline,
        n_maps=len(group), n_patterns=len(set(strata)),
        score_stage='Refined', failure_inclusive=subset == 'all_maps',
        baseline_mean_sec=float(base.mean()), relaxed_seed_mean_sec=float(relaxed.mean()),
        mean_difference_sec=mu, difference_sd_sec=sd, dz=dz,
        dz_status='defined' if dz is not None else 'undefined_zero_variance_or_n_lt_2',
        ci95_low_sec=low, ci95_high_sec=high,
        p_two_sided=pvalue, n_relaxed_smaller=int(np.count_nonzero(difference < -1e-9)),
        n_ties_1e9=int(np.count_nonzero(np.abs(difference) <= 1e-9)),
        bootstrap_replicates=boot_repeats, permutation_replicates=perm_repeats,
        resampling_seed=20261201, numpy_rng='PCG64', bootstrap_strata='pattern',
        comparison_family='tier4_and_tier5_x_BCD_WLG_x_T_Lw_8_tests',
        p_value_null='paired_difference_sign_exchangeability',
        original_claim_comparison=not(tier == 'tier_4' and baseline == 'WLG' and metric == 'L'),
        improvement_mean_pct=float(np.mean(list(improvements.values()))),
        improvement_sample_sd_pct=float(np.std(list(improvements.values()), ddof=1)),
    )
    for seed in SEEDS:
        result['relaxed_seed'+str(seed)+'_mean_sec'] = float(seed_values[seed].mean())
        result['seed'+str(seed)+'_improvement_pct'] = improvements[seed]
    per_map = []
    for index, (map_id, data) in enumerate(group):
        row = dict(dataset=dataset, subset=subset, tier=tier, map_id=map_id,
                   pattern=data['BCD']['pattern'], baseline=baseline, metric=result['metric'],
                   baseline_sec=float(base[index]), relaxed_mean_sec=float(relaxed[index]),
                   difference_sec=float(difference[index]), baseline_success=int(_success(data[baseline])))
        for seed in SEEDS:
            row['relaxed_seed'+str(seed)+'_sec'] = float(seed_values[seed][index])
            row['relaxed_seed'+str(seed)+'_success'] = int(_success(data['Relaxed-PPO-seed'+str(seed)]))
        per_map.append(row)
    return result, per_map


def analyze_table15(data, expected_per_tier=30, dataset='independent_synthetic900',
                    bootstrap_repeats=10000, permutation_repeats=100000):
    """data[map_id][method] has T,L,success,pattern,tier; no silent omissions."""
    groups = {}
    original_methods = ('BCD', 'WLG')+tuple(f'{family}-PPO-seed{seed}' for family in ('Strict', 'Relaxed') for seed in SEEDS)
    for tier in ('tier_4', 'tier_5'):
        group = [(m, d) for m, d in sorted(data.items()) if d['BCD']['tier'] == tier and d['BCD']['pattern'] in PATTERNS]
        require(len(group) == expected_per_tier, f'{tier}: expected {expected_per_tier}, found {len(group)}')
        counts = {pattern: sum(d['BCD']['pattern'] == pattern for _, d in group) for pattern in PATTERNS}
        require(len(set(counts.values())) == 1, 'Pattern-stratum counts differ: '+str(counts))
        for mapid, d in group:
            require(all(name in d for name in original_methods), 'Original method/seed missing: '+mapid)
        groups[tier] = group

    summaries, per_map, joint, completion, verdicts = [], [], [], [], []
    subsets = ('all_maps', 'common_success_original_four_families_all_three_seeds')
    for subset in subsets:
        current = []
        for tier, complete_group in groups.items():
            group = complete_group if subset == 'all_maps' else [(m,d) for m,d in complete_group if all(_success(d[x]) for x in original_methods)]
            completion.append(dict(dataset=dataset, tier=tier, subset=subset,
                                   total_maps=len(complete_group), included_maps=len(group),
                                   excluded_maps=len(complete_group)-len(group),
                                   common_success_methods=list(original_methods)))
            for seed in SEEDS:
                count = sum(all(d['Relaxed-PPO-seed'+str(seed)][metric] < d[b][metric]-1e-9
                                for b in ('BCD','WLG') for metric in METRICS) for _, d in group)
                joint.append(dict(dataset=dataset, subset=subset, tier=tier, seed=seed,
                                  n_maps=len(group), n_jointly_smaller=count,
                                  relaxed_success_count=sum(_success(d['Relaxed-PPO-seed'+str(seed)]) for _,d in group)))
            if len(group) < 2:
                continue
            for baseline in ('BCD', 'WLG'):
                for metric in METRICS:
                    summary, detail = _one_group(group, tier, baseline, metric, dataset, subset, bootstrap_repeats, permutation_repeats)
                    current.append(summary); per_map.extend(detail)
        if current:
            # The primary always has8 tests. An empty common-success tier is
            # retained as an unestimable member of its secondary 8-test family.
            ps = [r['p_two_sided'] for r in current]+[1.]*(8-len(current))
            adjusted = holm(ps)
            for row, adjusted_p in zip(current, adjusted):
                row['p_holm8'] = adjusted_p
            summaries.extend(current)
        for tier in groups:
            claimed = [r for r in current if r['tier'] == tier and r['original_claim_comparison']]
            expected = 3 if tier == 'tier_4' else 4
            if len(claimed) != expected:
                decision = 'not_estimable'
            elif any(r['mean_difference_sec'] >= 0 for r in claimed):
                decision = 'not_reproduced'
            elif all(r['p_holm8'] < .05 for r in claimed):
                decision = 'reproduced'
            else:
                decision = 'direction_only'
            verdicts.append(dict(dataset=dataset, subset=subset, tier=tier, conclusion=decision,
                                 interpretation='confirmatory' if dataset=='independent_synthetic900' else 'retrospective_existing_test_diagnostic',
                                 claim_comparisons=expected, adjustment_family_size=8,
                                 decision_uses='mean_difference_negative_and_Holm_p_lt_0.05',
                                 simultaneous_ci=False))
    return dict(summaries=summaries, per_map=per_map, joint_counts=joint,
                completion=completion, verdicts=verdicts)
