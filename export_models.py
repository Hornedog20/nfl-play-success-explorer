"""Run from the original notebook to export fitted models and verify parity."""
import json
from pathlib import Path
import numpy as np
from inference import predict, mlp_probability, gru_probability


def export_bundle(g, directory):
    """g is the notebook's globals(). No fitting or model selection is performed."""
    directory = Path(directory)
    pre = g['current_preprocessor']
    num = pre.named_transformers_['numeric']
    cat = pre.named_transformers_['categorical']
    logistic = g['logistic_model'].named_steps['model']
    hs = g['history_scaler']
    ss = g['strength_scaler']
    assert g['best_history_length'] == 1
    assert list(logistic.classes_) == [0, 1]
    assert pre.transformers_[0][0] == 'numeric'
    assert pre.transformers_[1][0] == 'categorical'
    assert cat.drop is None

    def spec(scaler):
        return {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()}

    def weights(model):
        return {name: tensor.detach().cpu().numpy().tolist() for name, tensor in model.state_dict().items()}

    bundle = {
        'current': {'numeric': list(g['numeric_features']), 'categorical': list(g['categorical_features']),
                    'levels': [levels.tolist() for levels in cat.categories_], **spec(num)},
        'history': {'numeric': list(g['history_numeric']), **spec(hs)},
        'strength': {'features': list(g['strength_features']), **spec(ss)},
        'logistic': {'coef': logistic.coef_[0].tolist(), 'intercept': float(logistic.intercept_[0])},
        'mlp': weights(g['mlp_strength_model']),
        'gru': weights(g['gru_strength_model']),
        'presets': [],
    }
    frame = g['strength_test_df'].reset_index(drop=True)
    preds = g['test_predictions']
    assert len(frame) == len(preds['GRU-1 + Team Strength'])
    diff = preds['GRU-1 + Team Strength'] - preds['MLP + Team Strength']
    # Only regulation plays with known previous play, compatible with the app's input controls.
    valid = frame['qtr'].between(1, 4) & frame['success_lag1'].notna() & frame['yardline_100'].between(1, 99) & frame['ydstogo'].between(1, 99)
    valid &= frame['ydstogo_lag1'].between(1, 99) & frame['down_lag1'].between(1, 4)
    valid &= frame['game_seconds_remaining'].between(0, 3600)
    valid &= (frame['game_seconds_remaining'] >= (4-frame['qtr'])*900) & (frame['game_seconds_remaining'] <= (5-frame['qtr'])*900)
    valid &= (frame['epa_lag1'] > 0).astype(int).eq(frame['success_lag1'])
    candidates = np.flatnonzero(valid.to_numpy())
    assert len(candidates) > 0
    selected = [int(candidates[np.argmax(diff[candidates])]), int(candidates[np.argmin(diff[candidates])])]
    assert len(set(selected)) == 2
    model_names = {'Logistic regression': 'Logistic Regression', 'MLP + team strength': 'MLP + Team Strength', 'GRU + team strength': 'GRU-1 + Team Strength'}

    def inputs(row):
        current = {k: float(row[k]) for k in g['baseline_features']}
        strength = {k: float(row[k]) for k in g['strength_features']}
        previous = None
        if not np.isnan(row['success_lag1']):
            previous = {k: float(row[k + '_lag1']) for k in ['is_pass','yards_gained','epa','down','ydstogo','success']}
        return current, strength, previous

    # Test exported raw-feature inference on a fixed sample including missing histories.
    sample = np.unique(np.concatenate([np.linspace(0, len(frame)-1, 200, dtype=int), selected, np.flatnonzero(frame['history_len'].to_numpy()==0)[:20]]))
    errors = {name: 0.0 for name in model_names}
    for pos in sample:
        row = frame.iloc[int(pos)]
        result = predict(bundle, *inputs(row))
        for name, original in model_names.items():
            errors[name] = max(errors[name], abs(result[name] - float(preds[original][pos])))
    for name, err in errors.items():
        print(f'{name:25s} maximum probability error: {err:.8f}')
        assert err < 1e-5, f'Prediction parity failed: {name}'

    for label, pos in zip(['Largest GRU increase', 'Largest GRU decrease'], selected):
        row = frame.iloc[pos]
        current, strength, previous = inputs(row)
        bundle['presets'].append({'label': f"{label} | {row['posteam']} vs {row['defteam']} (2025)",
            'game_id': str(row['game_id']), 'play_id': int(row['play_id']), 'current': current,
            'strength': strength, 'previous': previous, 'expected': predict(bundle, current, strength, previous)})

    # Include exact reported test metrics; round only on display.
    selected_metrics = g['test_results_df'].set_index('Model')
    bundle['test_metrics'] = {name: {metric: float(selected_metrics.loc[original, metric]) for metric in ['ROC-AUC','Accuracy','F1 Score','Brier Score']} for name, original in model_names.items()}
    # No raw data, credentials, or current-play outcome is exported.
    path = directory / 'model_bundle.json'
    with path.open('w', encoding='utf-8') as f:
        json.dump(bundle, f, allow_nan=False, separators=(',', ':'))
    # Reload serialized bundle and verify the preset results once more.
    saved = json.loads(path.read_text(encoding='utf-8'))
    for preset in saved['presets']:
        actual = predict(saved, preset['current'], preset['strength'], preset['previous'])
        assert all(abs(actual[k] - preset['expected'][k]) < 1e-7 for k in actual)
    print(f'Parity passed on {len(sample)} held-out observations (including missing history).')
    print('Saved:', path.resolve())
    print('Bundle size:', f'{path.stat().st_size / 1024:.1f} KB')
    for preset in saved['presets']:
        print(preset['label'], {k: round(v, 4) for k,v in preset['expected'].items()})
    return path
