"""Read-only saved prediction correspondence. No model, tracker or GUI imports."""
from dataclasses import dataclass
import colorsys
import hashlib
import json
from pathlib import Path

import numpy as np

LAYOUT = ['x', 'y', 'z', 'w', 'l', 'h', 'speed', 'yaw', 'yaw_rate']
# Absolute only: global translations must not gain a tolerance proportional to origin.
COMMON_ATOL = 1e-8  # meters, m/s, radians, rad/s and seconds in their native fields.
ERROR_ATOL = 1e-8  # meters, also used to validate stored versus recalculated XY error.
TEXT = ('scene_name', 'instance_token', 'source_sample_token', 'target_sample_token')
TIMES = ('source_timestamp_us', 'target_timestamp_us')
NUMERIC = {'source_state': 9, 'gt_target_state': 9, 'history_state': 9, 'history_context': 3}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


class EvaluationRun:
    def __init__(self, directory):
        self.directory = Path(directory).expanduser().resolve()
        self.path = self.directory/'prediction_samples.npz'
        with np.load(self.path, allow_pickle=False) as data:
            if data['state_layout'].tolist() != LAYOUT:
                raise ValueError('state_layout must be global CTRV9 '+str(LAYOUT))
            self.models = data['model_names'].tolist()
            if (not isinstance(self.models, list) or not self.models
                    or any(not isinstance(x, str) or not x for x in self.models)
                    or len(set(self.models)) != len(self.models)):
                raise ValueError('model_names must be a nonempty unique string list')
            fields = ('sample_id', *TEXT, *TIMES, *NUMERIC,
                      'actual_prediction_delta_t_s', 'history_state_timestamps_us')
            self.common = {key: data[key] for key in fields}
            self.history_layout = data['history_layout'].tolist() if 'history_layout' in data else ['speed', 'yaw_rate', 'delta_t_s']
        n = len(self.common['sample_id'])
        for field in ('sample_id', *TEXT):
            value = self.common[field]
            if value.shape != (n,) or value.dtype.kind != 'U' or np.any(value == ''):
                raise ValueError(field+' must be nonempty Unicode (N,)')
        if not n or len(set(self.common['sample_id'])) != n:
            raise ValueError('Empty or duplicate sample_id; ambiguous correspondence is rejected')
        for field, width in NUMERIC.items():
            value = self.common[field]
            if value.shape != (n, width) or not np.isfinite(value).all():
                raise ValueError('Invalid '+field)
            if width == 9 and np.any(value[:, 3:6] <= 0):
                raise ValueError('Nonpositive bbox dimensions in '+field)
        for field in (*TIMES, 'history_state_timestamps_us'):
            value = self.common[field]
            shape = (n, 2) if field == 'history_state_timestamps_us' else (n,)
            if value.shape != shape or value.dtype != np.int64 or np.any(value < 0):
                raise ValueError(field+' must contain int64 microseconds')
        c = self.common
        actual = (c['target_timestamp_us']-c['source_timestamp_us'])*1e-6
        history = c['history_state_timestamps_us']
        if (np.any(actual <= 0) or np.any(history[:, 0] >= history[:, 1])
                or np.any(history[:, 1] >= c['source_timestamp_us'])
                or c['actual_prediction_delta_t_s'].shape != (n,)
                or not np.allclose(actual, c['actual_prediction_delta_t_s'], rtol=0, atol=1e-12)
                or not np.allclose(c['history_context'][:, 2],
                    (c['source_timestamp_us']-history[:, 1])*1e-6, rtol=0, atol=1e-12)):
            raise ValueError('Invalid causal history/source/target timestamp or delta_t')
        self.index = {str(token): i for i, token in enumerate(c['sample_id'])}
        self.arrays = {}
        self.manifest = {}
        if (self.directory/'manifest.json').is_file():
            self.manifest = json.loads((self.directory/'manifest.json').read_text())
            frame = self.manifest.get('dataset', {}).get('coordinate_frame', 'global')
            if frame != 'global':
                raise ValueError('Expected global states, got '+str(frame))

    def load_model(self, key):
        if key not in self.models:
            raise ValueError('Model key absent from model_names: '+key)
        if key not in self.arrays:
            with np.load(self.path, allow_pickle=False) as data:
                names = ('predicted_target_state', 'used_prediction_delta_t_s', 'xy_error_m')
                required = [key+'__'+name for name in names]
                missing = [name for name in required if name not in data]
                if missing:
                    raise ValueError('Missing model fields: '+', '.join(missing))
                arrays = {name: data[key+'__'+name] for name in names}
            n = len(self.index)
            for name, values in arrays.items():
                if values.shape != ((n, 9) if name == 'predicted_target_state' else (n,)):
                    raise ValueError('Invalid shape: '+key+'__'+name)
            self.arrays[key] = arrays
        return self.arrays[key]

    def origin(self, key):
        return dict(eval_dir=str(self.directory), npz=str(self.path), model_key=key,
                    checkpoint=self.manifest.get('models', {}).get(key, {}).get('checkpoint'),
                    epoch=self.manifest.get('models', {}).get(key, {}).get('epoch'),
                    checkpoint_sha256=self.manifest.get('models', {}).get(key, {}).get('checkpoint_sha256'))


def check_common(base, base_row, other, other_row):
    if base.history_layout != other.history_layout:
        raise ValueError('history_layout differs')
    for name in TEXT:
        if base.common[name][base_row] != other.common[name][other_row]:
            raise ValueError(name+' differs')
    for name in (*TIMES, 'history_state_timestamps_us'):
        if not np.array_equal(base.common[name][base_row], other.common[name][other_row]):
            raise ValueError(name+' differs (timestamps require exact equality)')
    for name in (*NUMERIC, 'actual_prediction_delta_t_s'):
        if not np.allclose(base.common[name][base_row], other.common[name][other_row], rtol=0, atol=COMMON_ATOL):
            raise ValueError(name+' differs (absolute tolerance '+str(COMMON_ATOL)+')')


@dataclass
class Layer:
    alias: str
    run: object
    key: str
    origin: dict
    issue: str = ''


class Comparison:
    def __init__(self, eval_dir):
        self.base = EvaluationRun(eval_dir)
        self.layers = [Layer(key, self.base, key, self.base.origin(key)) for key in self.base.models]
        self.runs = {str(self.base.directory): self.base}
        self.cases = {}
        path = self.base.directory/'selected_cases.json'
        if path.is_file():
            cases = json.loads(path.read_text())['cases']
            self.cases = {name: list(rows) for name, rows in cases.items()}

    def add_run(self, alias, directory, key):
        if not alias or alias in {layer.alias for layer in self.layers}:
            raise ValueError('Duplicate/empty model alias: '+str(alias))
        origin = dict(eval_dir=str(Path(directory).expanduser().resolve()), model_key=key)
        try:
            run = self.runs.get(origin['eval_dir'])
            if run is None:
                run = EvaluationRun(directory); self.runs[origin['eval_dir']] = run
            if key not in run.models:
                raise ValueError('Model key absent from model_names: '+key)
            layer = Layer(alias, run, key, run.origin(key))
        except (OSError, KeyError, ValueError) as error:
            layer = Layer(alias, None, key, origin, str(error))
        self.layers.append(layer)

    def case_row(self, category, index):
        if category not in self.cases:
            raise ValueError('Unknown case category. Available: '+', '.join(self.cases))
        cases = self.cases[category]
        if not 0 <= index < len(cases):
            raise ValueError('Case index outside category (zero-based): '+str(index))
        token = cases[index]['sample_id']
        if token not in self.base.index:
            raise ValueError('Case sample_id is missing from base NPZ: '+token)
        return self.base.index[token]

    def available_categories(self):
        return [name for name, rows in self.cases.items()
                if rows and rows[0]['sample_id'] in self.base.index]

    def neighbors(self, row):
        c = self.base.common
        indices = np.flatnonzero((c['scene_name'] == c['scene_name'][row]) &
                                 (c['instance_token'] == c['instance_token'][row]))
        return indices[np.argsort(c['source_timestamp_us'][indices], kind='stable')]

    def predictions(self, row):
        token = str(self.base.common['sample_id'][row]); result = []
        for layer in self.layers:
            info = dict(alias=layer.alias, origin=layer.origin, status='N/A')
            try:
                if layer.issue:
                    raise ValueError(layer.issue)
                if token not in layer.run.index:
                    raise ValueError('sample_id missing from this run')
                j = layer.run.index[token]
                check_common(self.base, row, layer.run, j)
                arrays = layer.run.load_model(layer.key)
                state = arrays['predicted_target_state'][j]
                used, saved = float(arrays['used_prediction_delta_t_s'][j]), float(arrays['xy_error_m'][j])
                if (not np.isfinite(state).all() or np.any(state[3:6] <= 0)
                        or not np.isfinite([used, saved]).all() or used <= 0 or saved < 0):
                    raise ValueError('Nonfinite/invalid state, dimensions, used delta_t or stored XY error')
                target = self.base.common['gt_target_state'][row]
                error = float(np.linalg.norm(state[:2]-target[:2]))
                original_target = layer.run.common['gt_target_state'][j]
                own_error = float(np.linalg.norm(state[:2]-original_target[:2]))
                if not np.isclose(own_error, saved, rtol=1e-9, atol=ERROR_ATOL):
                    raise ValueError('Stored XY error differs from global XY recalculation: {} vs {}'.format(saved, own_error))
                yaw = float(np.arctan2(np.sin(state[7]-target[7]), np.cos(state[7]-target[7])))
                info.update(status='available', state=state, used_delta_t_s=used, xy_error_m=error,
                            stored_xy_error_m=saved, wrapped_yaw_error_rad=yaw)
            except (OSError, KeyError, TypeError, ValueError) as error:
                info['reason'] = str(error)
            result.append(info)
        return result

    def prediction_trails(self, row):
        """Deterministic prefix of this instance's independent saved predictions.

        Edges are visual links between consecutive keyframe predictions, never
        solver paths or an open-loop rollout. Missing/invalid rows break edges.
        """
        c = self.base.common
        ordered = self.neighbors(row)
        prefix = ordered[:int(np.flatnonzero(ordered == row)[0])+1]
        trails = [dict(alias=layer.alias, rows=[], states=[], target_timestamps_us=[],
                       used_delta_t_s=[], edges=[], last_ordinal=-2) for layer in self.layers]
        for ordinal, candidate_row in enumerate(prefix):
            for trail, item in zip(trails, self.predictions(int(candidate_row))):
                if item['status'] != 'available':
                    continue
                node = len(trail['rows'])
                if (trail['last_ordinal'] == ordinal-1 and trail['rows']
                        and c['target_sample_token'][trail['rows'][-1]] == c['source_sample_token'][candidate_row]):
                    trail['edges'].append((node-1, node))
                trail['rows'].append(int(candidate_row))
                trail['states'].append(item['state'])
                trail['target_timestamps_us'].append(int(c['target_timestamp_us'][candidate_row]))
                trail['used_delta_t_s'].append(item['used_delta_t_s'])
                trail['last_ordinal'] = ordinal
        for trail in trails:
            trail.pop('last_ordinal')
            trail['states'] = np.asarray(trail['states'], dtype=np.float64).reshape(-1, 9)
            trail['target_timestamps_us'] = np.asarray(trail['target_timestamps_us'], dtype=np.int64)
            trail['edges'] = np.asarray(trail['edges'], dtype=np.int32).reshape(-1, 2)
        return dict(origin_row=int(ordered[0]), rows=prefix, models=trails)

    def report(self, row):
        c = self.base.common
        result = {key: str(c[key][row]) for key in ('sample_id', *TEXT)}
        result.update({key: int(c[key][row]) for key in TIMES})
        result.update(actual_delta_t_s=float(c['actual_prediction_delta_t_s'][row]),
                      source_speed_m_s=float(c['source_state'][row, 6]),
                      source_yaw_rate_rad_s=float(c['source_state'][row, 8]),
                      history_context=c['history_context'][row].tolist(),
                      independent_one_step=True, time_range_enabled=False,
                      models=[{key: value.tolist() if isinstance(value, np.ndarray) else value
                               for key, value in info.items()} for info in self.predictions(row)])
        return result


def model_styles(layers, config):
    styles = {}
    for layer in layers:
        hue = int(hashlib.sha256(layer.alias.encode()).hexdigest()[:8], 16)/0xffffffff
        default = dict(label=layer.alias, color=list(colorsys.hsv_to_rgb(hue, .65, 1.)), visible=True)
        style = dict(default, **config.get('models', {}).get(layer.alias, {}))
        if set(style) != {'label', 'color', 'visible'}:
            raise ValueError('Model style permits only label/color/visible: '+layer.alias)
        color = np.asarray(style['color'], dtype=float)
        if (not isinstance(style['label'], str) or type(style['visible']) is not bool
                or color.shape != (3,) or not np.isfinite(color).all() or np.any((color < 0) | (color > 1))):
            raise ValueError('Invalid model style: '+layer.alias)
        styles[layer.alias] = style
    if styles and not any(style['visible'] for style in styles.values()):
        next(iter(styles.values()))['visible'] = True
    return styles
