"""
Batch vapor-pressure prediction from a CSV of (SMILES, temperature) rows.

Usage:
    python predict.py --input example_input.csv --output predictions.csv

Input CSV requirements:
    Two required columns: `smiles` and `temperature_K`.
      - smiles:        a valid SMILES string
      - temperature_K: the REAL temperature in Kelvin (e.g. 298.15) — NOT a
                        reduced temperature. This script divides it by 1500
                        internally to get the reduced temperature Tr the
                        model was trained on (Tr = T(K) / 1500). See
                        README.md for why 1500 K and what it means.
    A molecule can appear on multiple rows with different temperatures.

Output CSV columns:
    smiles, temperature_K, reduced_temperature, pred_lnP_kPa, pred_P_kPa
    (plus A, B, C, D, E — the per-molecule Wagner-25 coefficients — unless
    --no_coefficients is passed)

Run `python predict.py --help` for all options.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import paddle

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_DIR = os.path.join(_THIS_DIR, "model")
sys.path.insert(0, _MODEL_DIR)

from pahelix.model_zoo.gem_model import GeoGNNModel
from pahelix.utils import load_json_config

from downstream_model import DownstreamModel
from featurizer import DownstreamTransformFn, DownstreamCollateFn

COMPOUND_ENCODER_CONFIG_PATH = os.path.join(_MODEL_DIR, "configs", "geognn_l8.json")
MODEL_CONFIG_PATH = os.path.join(_MODEL_DIR, "configs", "down_mlp3.json")
MODEL_STATE_PATH = os.path.join(_MODEL_DIR, "weights", "model.pdparams")

# Fixed normalization constant used at training time: Tr = T(K) / TC_FIXED.
# This is NOT a per-molecule critical temperature — see README.md.
TC_FIXED = 1500.0


def load_input_csv(csv_path):
    """
    Load the prediction CSV.

    Required columns: smiles, temperature_K (real Kelvin — this function
    converts to the reduced temperature Tr = T / TC_FIXED here, once, so
    everything downstream works in reduced-temperature space).
    """
    df = pd.read_csv(csv_path)
    missing = {'smiles', 'temperature_K'} - set(df.columns)
    if missing:
        raise ValueError(
            f"Input CSV missing columns: {missing}. "
            f"Required columns are 'smiles' and 'temperature_K' (real Kelvin)."
        )

    rows = []
    out_of_range = []
    for _, row in df.iterrows():
        smiles = row['smiles']
        temperature_k = float(row['temperature_K'])
        tr = temperature_k / TC_FIXED
        if not (0.0 < tr <= 1.0):
            out_of_range.append((smiles, temperature_k))
            continue
        rows.append({'smiles': smiles, 'temperature_K': temperature_k, 'temperature': tr})

    if out_of_range:
        print(
            f"Warning: {len(out_of_range)} row(s) skipped — temperature_K must be in "
            f"(0, {TC_FIXED}] K (reduced temperature Tr = T/{TC_FIXED:.0f} must be in "
            f"(0, 1]). Skipped: {out_of_range[:10]}"
            + (" ..." if len(out_of_range) > 10 else "")
        )
    return rows


def build_model(compound_encoder_config, model_config, state_path):
    compound_encoder = GeoGNNModel(compound_encoder_config)
    model = DownstreamModel(model_config, compound_encoder)
    model.set_state_dict(paddle.load(state_path))
    model.eval()
    print(f"Loaded model weights: {state_path}")
    return model


def get_coefficients(model, atom_bond_graphs, bond_angle_graphs):
    """Extract Wagner-25 coefficients A..E for each molecule in the batch."""
    with paddle.no_grad():
        _, _, graph_repr = model.compound_encoder(atom_bond_graphs, bond_angle_graphs)
        graph_repr = model.norm(graph_repr)
        h = model.trunk(graph_repr)
        A = model.head_A(h).numpy().reshape(-1)
        B = model.head_B(h).numpy().reshape(-1)
        C = model.head_C(h).numpy().reshape(-1)
        D = model.head_D(h).numpy().reshape(-1)
        E = model.head_E(h).numpy().reshape(-1)
    return A, B, C, D, E


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', default='example_input.csv', help='Input CSV path (default: example_input.csv)')
    parser.add_argument('--output', default='predictions.csv', help='Output CSV path (default: predictions.csv)')
    parser.add_argument('--batch_size', type=int, default=256, help='Molecules per inference batch (default: 256)')
    parser.add_argument('--no_coefficients', action='store_true', help='Skip writing the Wagner-25 A-E columns')
    args = parser.parse_args()

    compound_encoder_config = load_json_config(COMPOUND_ENCODER_CONFIG_PATH)
    model_config = load_json_config(MODEL_CONFIG_PATH)
    model_config['task_type'] = 'regr'
    model_config['num_tasks'] = 1

    model = build_model(compound_encoder_config, model_config, MODEL_STATE_PATH)

    transform_fn = DownstreamTransformFn(is_inference=True)
    collate_fn = DownstreamCollateFn(
        atom_names=compound_encoder_config['atom_names'],
        bond_names=compound_encoder_config['bond_names'],
        bond_float_names=compound_encoder_config['bond_float_names'],
        bond_angle_float_names=compound_encoder_config['bond_angle_float_names'],
        task_type='regr',
        is_inference=True,
    )

    raw_data = load_input_csv(args.input)
    num_rows = len(raw_data)
    if num_rows == 0:
        print("No valid rows to predict on. Exiting.")
        return
    num_batches = (num_rows + args.batch_size - 1) // args.batch_size
    print(f"Loaded {num_rows} rows from {args.input} -> {num_batches} batches of {args.batch_size}")

    if os.path.exists(args.output):
        os.remove(args.output)

    failed = []
    wrote_header = False
    total_written = 0

    for b in range(num_batches):
        chunk = raw_data[b * args.batch_size: (b + 1) * args.batch_size]

        featurized = []
        temp_k_list = []  # transform_fn's output dict doesn't carry temperature_K through, so track it in parallel
        for item in chunk:
            feat = transform_fn(item)
            if feat is None:
                failed.append(item['smiles'])
            else:
                featurized.append(feat)
                temp_k_list.append(item['temperature_K'])

        if not featurized:
            continue

        atom_bond_graphs, bond_angle_graphs, T_batch = collate_fn(featurized)
        atom_bond_graphs = atom_bond_graphs.tensor()
        bond_angle_graphs = bond_angle_graphs.tensor()
        T_batch_tensor = paddle.to_tensor(T_batch, dtype='float32')

        with paddle.no_grad():
            pred_lnP = model(atom_bond_graphs, bond_angle_graphs, T_batch_tensor).numpy()  # [b, 1]

        coeffs = None if args.no_coefficients else get_coefficients(model, atom_bond_graphs, bond_angle_graphs)

        records = []
        for j, feat in enumerate(featurized):
            record = {
                'smiles': feat['smiles'],
                'temperature_K': temp_k_list[j],
                'reduced_temperature': float(feat['temperature']),
                'pred_lnP_kPa': float(pred_lnP[j, 0]),
                'pred_P_kPa': float(np.exp(pred_lnP[j, 0])),
            }
            if coeffs is not None:
                record['A'] = float(coeffs[0][j])
                record['B'] = float(coeffs[1][j])
                record['C'] = float(coeffs[2][j])
                record['D'] = float(coeffs[3][j])
                record['E'] = float(coeffs[4][j])
            records.append(record)

        batch_df = pd.DataFrame(records)
        batch_df.to_csv(args.output, mode='a', header=not wrote_header, index=False)
        wrote_header = True
        total_written += len(records)

        if (b + 1) % 20 == 0 or (b + 1) == num_batches:
            print(f"Batch {b + 1}/{num_batches} done, {total_written} predictions written so far")

    if failed:
        print(f"Warning: {len(failed)} SMILES failed 3D featurization: {failed}")

    print(f"\nSaved {total_written} predictions -> {args.output}")


if __name__ == '__main__':
    main()
