"""
Inference-only entry point for the GEM-Wagner vapor pressure model.

Loads the fine-tuned checkpoint once (see `_load`) and exposes `predict_one`,
which takes a SMILES string and a real temperature in Kelvin and returns the
predicted vapor pressure.

This module has no web-framework dependency on purpose, so it can be tested
directly from a plain Python shell without running the API:

    >>> from inference import predict_one
    >>> predict_one("CCO", 323.0)
"""
import os
import sys

import numpy as np
import paddle

# Make this directory importable as a path root, so `import pahelix` resolves
# to the vendored copy in ./pahelix, and sibling modules (downstream_model,
# equation, featurizer) import as top-level modules.
_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

from pahelix.model_zoo.gem_model import GeoGNNModel
from pahelix.utils import load_json_config

from downstream_model import DownstreamModel
from featurizer import DownstreamTransformFn, DownstreamCollateFn

COMPOUND_ENCODER_CONFIG_PATH = os.path.join(_MODEL_DIR, "configs", "geognn_l8.json")
MODEL_CONFIG_PATH = os.path.join(_MODEL_DIR, "configs", "down_mlp3.json")
MODEL_STATE_PATH = os.path.join(_MODEL_DIR, "weights", "model.pdparams")

# Fixed normalization constant used when the model was trained: Tr = T(K) / TC_FIXED.
# This is NOT a per-molecule critical temperature, just a global scaling constant.
TC_FIXED = 1500.0

_model = None
_transform_fn = None
_collate_fn = None


class InvalidSmilesError(ValueError):
    """Raised when RDKit/the featurizer cannot turn a SMILES into a 3D graph."""


def _load():
    """Load the model + featurizer once; safe to call repeatedly (no-op after first call)."""
    global _model, _transform_fn, _collate_fn
    if _model is not None:
        return

    compound_encoder_config = load_json_config(COMPOUND_ENCODER_CONFIG_PATH)
    model_config = load_json_config(MODEL_CONFIG_PATH)
    model_config['task_type'] = 'regr'
    model_config['num_tasks'] = 1

    compound_encoder = GeoGNNModel(compound_encoder_config)
    model = DownstreamModel(model_config, compound_encoder)
    model.set_state_dict(paddle.load(MODEL_STATE_PATH))
    model.eval()

    _model = model
    _transform_fn = DownstreamTransformFn(is_inference=True)
    _collate_fn = DownstreamCollateFn(
        atom_names=compound_encoder_config['atom_names'],
        bond_names=compound_encoder_config['bond_names'],
        bond_float_names=compound_encoder_config['bond_float_names'],
        bond_angle_float_names=compound_encoder_config['bond_angle_float_names'],
        task_type='regr',
        is_inference=True,
    )
    print(f"[inference] model loaded from {MODEL_STATE_PATH}", file=sys.stderr)


def predict_one(smiles: str, temperature_k: float) -> dict:
    """
    Predict vapor pressure for one (smiles, temperature) pair.

    Args:
        smiles: SMILES string.
        temperature_k: real temperature in Kelvin. Internally divided by the
            fixed normalization constant (TC_FIXED = 1500 K) to get the
            reduced temperature Tr the model was trained on.

    Returns:
        dict with smiles, temperature_k, reduced_temperature, pred_lnP_kPa,
        pred_P_kPa.

    Raises:
        ValueError: temperature_k is outside the model's valid (0, TC_FIXED] range.
        InvalidSmilesError: the SMILES could not be parsed/featurized.
    """
    _load()

    temperature_k = float(temperature_k)
    tr = temperature_k / TC_FIXED
    if not (0.0 < tr <= 1.0):
        raise ValueError(
            f"temperature_k={temperature_k} -> reduced temperature Tr={tr:.4f} is "
            f"outside the model's valid range (0, {TC_FIXED}] K"
        )

    feat = _transform_fn({'smiles': smiles, 'temperature': tr})
    if feat is None:
        raise InvalidSmilesError(f"Could not featurize SMILES: {smiles!r}")

    atom_bond_graph, bond_angle_graph, T_batch = _collate_fn([feat])
    atom_bond_graph = atom_bond_graph.tensor()
    bond_angle_graph = bond_angle_graph.tensor()
    T_batch_tensor = paddle.to_tensor(T_batch, dtype='float32')

    with paddle.no_grad():
        pred_lnP = _model(atom_bond_graph, bond_angle_graph, T_batch_tensor).numpy()

    lnP = float(pred_lnP[0, 0])
    return {
        'smiles': smiles,
        'temperature_k': temperature_k,
        'reduced_temperature': tr,
        'pred_lnP_kPa': lnP,
        'pred_P_kPa': float(np.exp(lnP)),
    }


def _wagner25_np(A, B, C, D, E, Tr):
    """Plain-numpy copy of equation.Wagner25, vectorized over an array of Tr."""
    tau = 1.0 - Tr
    return A + (B * tau + C * tau ** 1.5 + D * tau ** 2.5 + E * tau ** 5.0) / Tr


def predict_trend(smiles: str, temperature_start_k: float, temperature_end_k: float,
                   step_k: float = 1.0) -> dict:
    """
    Predict a vapor-pressure trend for one molecule over a temperature range.

    The molecule only needs to go through the GNN once - the 5 Wagner
    coefficients (A..E) depend on the molecule, not on temperature - so this
    is one featurize+forward pass no matter how many temperature points are
    requested, followed by a cheap vectorized numpy evaluation of the Wagner
    equation at each point.

    Args:
        smiles: SMILES string.
        temperature_start_k, temperature_end_k: inclusive range in Kelvin.
        step_k: spacing between points in Kelvin (default 1 K).

    Returns:
        dict with smiles and `points`: a list of
        {temperature_k, reduced_temperature, pred_lnP_kPa, pred_P_kPa}.
    """
    _load()

    t_start = float(temperature_start_k)
    t_end = float(temperature_end_k)
    step = float(step_k)

    if step <= 0:
        raise ValueError("step_k must be positive")
    if t_start > t_end:
        raise ValueError("temperature_start_k must be <= temperature_end_k")
    for label, t in [("temperature_start_k", t_start), ("temperature_end_k", t_end)]:
        tr = t / TC_FIXED
        if not (0.0 < tr <= 1.0):
            raise ValueError(
                f"{label}={t} -> reduced temperature Tr={tr:.4f} is outside the "
                f"model's valid range (0, {TC_FIXED}] K"
            )

    n_points = int((t_end - t_start) / step) + 1
    MAX_POINTS = 5000
    if n_points > MAX_POINTS:
        raise ValueError(
            f"Requested {n_points} points, which is more than the {MAX_POINTS} limit - "
            f"use a larger step_k."
        )

    # Featurize + run the GNN encoder ONCE for this molecule.
    feat = _transform_fn({'smiles': smiles, 'temperature': 0.0})  # placeholder T, unused by the graph
    if feat is None:
        raise InvalidSmilesError(f"Could not featurize SMILES: {smiles!r}")

    atom_bond_graph, bond_angle_graph, _ = _collate_fn([feat])
    atom_bond_graph = atom_bond_graph.tensor()
    bond_angle_graph = bond_angle_graph.tensor()

    with paddle.no_grad():
        _, _, graph_repr = _model.compound_encoder(atom_bond_graph, bond_angle_graph)
        graph_repr = _model.norm(graph_repr)
        h = _model.trunk(graph_repr)
        A = float(_model.head_A(h).numpy().reshape(-1)[0])
        B = float(_model.head_B(h).numpy().reshape(-1)[0])
        C = float(_model.head_C(h).numpy().reshape(-1)[0])
        D = float(_model.head_D(h).numpy().reshape(-1)[0])
        E = float(_model.head_E(h).numpy().reshape(-1)[0])

    temperatures_k = t_start + step * np.arange(n_points)
    temperatures_k = np.minimum(temperatures_k, t_end)  # guard float drift on the last point
    reduced_temps = temperatures_k / TC_FIXED
    lnP = _wagner25_np(A, B, C, D, E, reduced_temps)
    P = np.exp(lnP)

    points = [
        {
            'temperature_k': float(t),
            'reduced_temperature': float(tr),
            'pred_lnP_kPa': float(lp),
            'pred_P_kPa': float(p),
        }
        for t, tr, lp, p in zip(temperatures_k, reduced_temps, lnP, P)
    ]
    return {'smiles': smiles, 'points': points}


if __name__ == '__main__':
    # quick manual smoke test: python inference.py "CCO" 323.0
    test_smiles = sys.argv[1] if len(sys.argv) > 1 else "CCO"
    test_temp = float(sys.argv[2]) if len(sys.argv) > 2 else 323.0
    print(predict_one(test_smiles, test_temp))
