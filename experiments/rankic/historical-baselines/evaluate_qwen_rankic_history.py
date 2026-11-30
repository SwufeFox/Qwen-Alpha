"""Evaluate static and causal rolling factor medians against saved RankIC predictions."""
from __future__ import annotations

from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from zipfile import ZipFile

import numpy as np


HISTORY_DAYS = 90
METHODS = ('factor_train_median', 'factor_rolling_median_90d')
SAVED_METHODS = {('mean', 'joint'), ('numeric_transformer', 'joint')}
COMPARISONS = (
    ('factor_train_median_vs_global_mean', 'mean', 'joint', METHODS[0], 'joint'),
    ('factor_rolling_median_vs_global_mean', 'mean', 'joint', METHODS[1], 'joint'),
    ('rolling_vs_train_median', METHODS[0], 'joint', METHODS[1], 'joint'),
    ('transformer_vs_factor_train_median', METHODS[0], 'joint', 'numeric_transformer', 'joint'),
    ('transformer_vs_factor_rolling_median', METHODS[1], 'joint', 'numeric_transformer', 'joint'),
)


def rolling_history(decision, decisions, label_end, available, days=HISTORY_DAYS):
    start = decisions.searchsorted(decision - np.timedelta64(days, 'D'), side='left')
    end = decisions.searchsorted(decision, side='left')
    mature = (label_end[start:end] < decision) & (available[start:end] < decision)
    return np.flatnonzero(mature) + start


def _pair_results(rows, settings):
    from qwen_alpha.reporting import evaluate_predictions

    return [item for item in evaluate_predictions(rows, comparisons=COMPARISONS, **settings)['comparisons']
            if item['scope'] == 'seen']


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main(source_file, output):
    from qwen_alpha.rankic import _code_revision, _inventory, _market
    from qwen_alpha.rankic_data import make_folds

    with ZipFile(source_file) as archive:
        experiment = json.loads(archive.read('experiment.json'))
        frozen_manifest = json.loads(archive.read('data_manifest.json'))
        provenance = json.loads(archive.read('provenance.json'))
        text = archive.read('saved_predictions.csv')
    if sha256(text).hexdigest() != provenance['selected_predictions_sha256']:
        raise ValueError('Saved comparison predictions differ from their expected digest')
    if experiment['phase'] != 'validation' or _code_revision() != experiment['code_sha256']:
        raise ValueError('Require a validation run and the exact released market pipeline')
    saved = list(csv.DictReader(text.decode('utf-8').splitlines()))
    config = experiment['config']
    seeds = [str(seed) for seed in config['seeds']]
    print('[qwen-history] Rebuilding the pinned validation labels', flush=True)
    data = _market(config, Path('/content/qwen-history-cache'), 'validation')
    for key in ('source', 'calendar', 'factor_inventory_sha256', 'labels'):
        if data.manifest[key] != frozen_manifest[key]:
            raise ValueError(f'Market provenance changed: {key}')
    folds = make_folds(data, config, 'validation')
    if _inventory(folds, data) != experiment['folds']:
        raise ValueError('Label fold inventory differs from the saved study')
    samples = data.samples
    decisions = data.decision_time[samples.day]
    factor_rows = {index: np.flatnonzero(samples.factor == index) for index in range(len(data.candidates))}
    by_key = {}
    for row in saved:
        key = tuple(row[name] for name in ('fold', 'date', 'factor', 'seed', 'model', 'view'))
        if key in by_key:
            raise ValueError(f'Duplicate saved prediction {key}')
        by_key[key] = row
    new_rows = []
    consumed = set()
    static_history = []
    rolling_support = []
    for fold in folds:
        train_medians = {}
        for index in np.unique(samples.factor[fold.train]):
            train = fold.train[samples.factor[fold.train] == index]
            median = float(np.median(samples.target[train]))
            train_medians[index] = (median, len(train), str(samples.label_available[train].max()))
            static_history.append({'fold': fold.name, 'factor': data.candidates[index].name,
                                   'median': median, 'n': len(train),
                                   'latest_label_available': str(samples.label_available[train].max())})
        print(f'[qwen-history] {fold.name}: {len(fold.evaluate["seen"])} validation rows', flush=True)
        for row in fold.evaluate['seen']:
            day, index = samples.day[row], samples.factor[row]
            factor = data.candidates[index]
            date = str(data.dates[day])
            decision = decisions[row]
            fixed, n_train, train_available = train_medians[index]
            history = factor_rows[index]
            eligible = history[rolling_history(decision, decisions[history],
                                               samples.label_end[history], samples.label_available[history])]
            if eligible.size:
                rolling = float(np.median(samples.target[eligible]))
                rolling_available = str(samples.label_available[eligible].max())
            else:
                rolling, rolling_available = fixed, train_available
            rolling_support.append({'fold': fold.name, 'date': date, 'factor': factor.name,
                                    'rolling_n': len(eligible), 'used_static_fallback': not len(eligible)})
            metadata = {'scope': 'seen', 'target': float(samples.target[row]), 'assets': int(samples.asset_count[row]),
                        'label_end': str(samples.label_end[row]), 'label_available': str(samples.label_available[row]),
                        'family': factor.family}
            for seed in seeds:
                for model, view in SAVED_METHODS:
                    key = (fold.name, date, factor.name, seed, model, view)
                    previous = by_key[key]
                    exact = {**previous, 'target': float(previous['target']), 'assets': int(previous['assets'])}
                    if any(exact[key] != value for key, value in metadata.items()):
                        raise ValueError(f'Archived and rebuilt target disagree at {key}')
                    consumed.add(key)
                for model, value, count, available in (
                    (METHODS[0], fixed, n_train, train_available),
                    (METHODS[1], rolling, len(eligible), rolling_available),
                ):
                    new_rows.append({'fold': fold.name, 'date': date, 'factor': factor.name,
                                     'seed': seed, 'model': model, 'view': 'joint', 'prediction': value,
                                     **metadata, 'decision_time': str(decision), 'history_n': count,
                                     'latest_history_label_available': available})
    if consumed != set(by_key):
        raise ValueError('Saved predictions include rows outside the reconstructed validation set')
    rows = [*saved, *new_rows]
    settings = config['inference']
    from qwen_alpha.reporting import evaluate_predictions

    report = evaluate_predictions(rows, comparisons=COMPARISONS, **settings)
    report['comparisons'] = [item for item in report['comparisons'] if item['scope'] == 'seen']
    report['by_fold'] = {fold.name: _pair_results((row for row in rows if row['fold'] == fold.name), settings)
                         for fold in folds}
    families = sorted({row['family'] for row in rows})
    report['by_family'] = {name: _pair_results((row for row in rows if row['family'] == name), settings)
                           for name in families}
    report['by_factor'] = {factor: _pair_results((row for row in rows if row['factor'] == factor), settings)
                           for factor in sorted({row['factor'] for row in rows})}
    support_counts = [entry['rolling_n'] for entry in rolling_support]
    report.update(status='complete', phase='validation', planned_rolling_calendar_days=HISTORY_DAYS,
                  rolling_history='Past candidate dates in [t-90 days, t). Both label end and publication strictly before t.',
                  fixed_history='Same factor within the existing maturity-purged training rows for the fold.',
                  fallback='When no rolling labels are available, use the same fold and factor training median.',
                  evaluated_saved_rows=len(saved), new_prediction_rows=len(new_rows),
                  validated_unique_targets=len(rolling_support),
                  rolling_history_size={'min': min(support_counts), 'median': float(np.median(support_counts)),
                                        'max': max(support_counts), 'fallbacks': support_counts.count(0)},
                  static_history=static_history,
                  provenance={**provenance, 'parent_code_sha256': experiment['code_sha256'],
                              'parent_factor_inventory_sha256': data.manifest['factor_inventory_sha256'],
                              'python': platform.python_version(), 'numpy': np.__version__, 'compute': 'Colab CPU'})
    output.mkdir(parents=True, exist_ok=True)
    for filename, records in (('historical_predictions.csv', new_rows), ('rolling_history_support.csv', rolling_support)):
        with (output / filename).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    _write_json(output / 'historical_baselines_report.json', report)
    _write_json(output / 'experiment.json', experiment)
    _write_json(output / 'data_manifest.json', data.manifest)
    (output / 'saved_predictions.csv').write_bytes(text)
    (output / 'evaluate_qwen_rankic_history.py').write_bytes(Path(__file__).read_bytes())
    print(f'[qwen-history] Verified {len(rolling_support)} matched labels and wrote {len(new_rows)} predictions', flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
