# gem_vp_prediction

Predict a pure-compound's vapor pressure from its SMILES string and a temperature,
using a graph neural network transfer-learned from a pretrained molecular
representation model and fine-tuned on NIST vapor-pressure data.

A live single-molecule/trend demo of this same model is also available as a small
web app ([gem_vp](https://discovered-fruits-strip-trusts.trycloudflare.com)); this
repository is the batch/offline version — point it at your own CSV of molecules and
temperatures and it predicts all of them.

## How it works

### 1. Pretrained encoder: GEM (Geometry-Enhanced Molecular representation)

The molecular encoder is **GeoGNN**, from **GEM** (*Geometry-enhanced molecular
representation learning for property prediction*, Fang et al., *Nature Machine
Intelligence*, 2021 — https://www.nature.com/articles/s42256-021-00438-4), part of
Baidu's [PaddleHelix](https://github.com/PaddlePaddle/PaddleHelix) toolkit. GEM is
pretrained via self-supervised learning on millions of unlabeled molecules using
geometry-aware pretext tasks (bond length/bond angle/dihedral prediction alongside
standard masked-attribute prediction), so it learns a 3D-geometry-aware molecular
representation before ever seeing a vapor-pressure label. `model/pahelix/` here is a
trimmed, inference-only vendored copy of the parts of PaddleHelix needed to load and
run that encoder (the full PaddleHelix repo includes many unrelated models we don't
need for inference).

### 2. Transfer learning: fine-tuning on NIST vapor-pressure data

Starting from the pretrained GeoGNN weights, we **fine-tune** on a vapor-pressure
dataset derived from **NIST** thermodynamic data. Rather than fine-tuning a single
scalar output, the downstream model (`model/downstream_model.py`) attaches five
regression heads on top of the GeoGNN graph representation, predicting five
molecule-specific coefficients **A, B, C, D, E** — the parameters of the **Wagner-25
equation**, a standard empirical vapor-pressure correlation:

```
ln(P / kPa) = A + (B·τ + C·τ^1.5 + D·τ^2.5 + E·τ^5) / Tr
τ = 1 − Tr
Tr = T / Tc      (reduced temperature)
```

So instead of the network predicting a pressure directly at one temperature, it
predicts a whole Wagner-25 *curve* per molecule (A–E depend only on molecular
structure), and the equation is evaluated at whatever temperature you ask for. This
lets one fine-tuned model reproduce the full pressure-vs-temperature curve NIST
reports per compound (NIST typically has several measured (T, P) points per
substance), rather than a single point.

**Implementation note on Tc:** this model uses a **fixed** normalization constant
`Tc = 1500 K` for every molecule (`Tr = T(K) / 1500`) rather than each molecule's real
critical temperature. This was the convention used during training and is *not* a
physical per-molecule Tc — it's why `predict.py` divides your input temperature by
1500 rather than looking up a critical temperature per compound. Consequently, valid
input temperatures are in **(0, 1500) K**.

### 3. Inference

`predict.py`:
1. Reads your CSV (`smiles`, `temperature_K` — real Kelvin).
2. Converts each temperature to reduced form (`Tr = T / 1500`) internally.
3. Builds each molecule's 3D graph (RDKit + MMFF94 conformer generation) and runs it
   through GeoGNN once to get the five Wagner-25 coefficients.
4. Evaluates the Wagner-25 equation at your requested `Tr` to get `ln(P/kPa)`, then
   `P = exp(ln P)`.
5. Streams results to your output CSV in batches (default 256 molecules/batch), so it
   scales to large inputs (tested on 150k+ rows) without holding everything in memory.

## Installation

Requires Python 3.7+ (this is the same version constraint as PaddlePaddle 2.6/PGL).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If `paddlepaddle==2.6.2` isn't available as a wheel for your platform, check
`pip index versions paddlepaddle` and use the closest available version — avoid
jumping to a major version bump (e.g. 3.x) unless you've verified it still loads this
checkpoint correctly.

## Usage

Try it on the included example first — `example_input.csv` is a real subset (80
molecules, 2 temperatures each = 160 rows) of an acrylate/methacrylate monomer
screening set, so it's representative of the kind of low-volatility, structurally
complex molecules this checkpoint was tuned for (rather than everyday small solvents,
which the model handles less reliably — see Limitations below):

```bash
python predict.py --input example_input.csv --output predictions.csv
```

Then run it on your own data — build a CSV with exactly these two columns:

| smiles | temperature_K |
|---|---|
| CCO | 298.15 |
| CCO | 350.0 |
| c1ccccc1 | 310.0 |

- `smiles`: any RDKit-parseable SMILES string.
- `temperature_K`: the **real temperature in Kelvin** you want the vapor pressure
  at — not a reduced temperature. The script divides it by 1500 internally. Rows
  with `temperature_K` outside `(0, 1500)` are skipped with a warning.
- The same molecule can appear on multiple rows at different temperatures (see the
  `example_input.csv` row for ethanol at both 298.15 K and 350 K) — that's exactly
  how the model was trained (NIST provides several T/P points per compound).

```bash
python predict.py --input your_molecules.csv --output your_predictions.csv
```

Optional flags:
```bash
python predict.py --input your_molecules.csv --output out.csv \
    --batch_size 512 \       # molecules per inference batch (default 256)
    --no_coefficients        # omit the per-molecule Wagner-25 A-E columns
```

### Output columns

| column | meaning |
|---|---|
| `smiles` | echoed from input |
| `temperature_K` | echoed from input |
| `reduced_temperature` | `temperature_K / 1500` |
| `pred_lnP_kPa` | predicted `ln(P / kPa)` |
| `pred_P_kPa` | predicted vapor pressure in kPa, `exp(pred_lnP_kPa)` |
| `A, B, C, D, E` | this molecule's fitted Wagner-25 coefficients (unless `--no_coefficients`) |

### Using it from Python instead of the CLI

`model/inference.py` exposes a standalone function if you'd rather call this from
your own script for a handful of molecules, without going through the CSV/batch path:

```python
import sys
sys.path.insert(0, "model")
from inference import predict_one

predict_one("CCO", 298.15)
# {'smiles': 'CCO', 'temperature_k': 298.15, 'reduced_temperature': 0.1987,
#  'pred_lnP_kPa': ..., 'pred_P_kPa': ...}
```

## Repository layout

```
predict.py              batch CLI entry point (this is what you run)
example_input.csv        a small sample input to try first
model/
  inference.py            single-molecule Python API (predict_one / predict_trend)
  downstream_model.py      5-head Wagner-25 regression model on top of GeoGNN
  equation.py              Wagner-25 equation (PaddlePaddle implementation)
  featurizer.py            SMILES -> 3D graph featurization (RDKit + MMFF94)
  configs/                 GeoGNN + downstream model architecture configs
  weights/model.pdparams   fine-tuned checkpoint
  pahelix/                 trimmed, inference-only vendored subset of PaddleHelix
                            (GeoGNN encoder + the network/util modules it needs)
```

## Limitations / disclaimer

This is a research tool. Predictions are model outputs, not experimental
measurements — validate against real data before relying on them for anything
safety- or compliance-critical. The model is only as good as its training
distribution; expect degraded accuracy for molecule classes underrepresented in
NIST's vapor-pressure data (e.g. large/exotic structures, ionic species, radicals),
and predictions outside the fitted temperature range for a given compound
extrapolate the Wagner-25 curve rather than reflecting measured behavior.

**Small/common molecules are a known weak spot.** Spot-checking a handful of everyday
solvents against literature values at 298.15 K, most were underpredicted by roughly
1.5–2.5x (e.g. benzene, hexane, chloroform), and water/methanol were off by an order
of magnitude or more (water in particular was predicted *above* atmospheric pressure,
which is not physically plausible at room temperature). This checkpoint was tuned with
acrylate/methacrylate monomer screening in mind (see `example_input.csv`) — treat
predictions for small, simple, everyday molecules with extra caution until validated
against a reference value.

## License

This repository is licensed under **CC BY-NC-SA 4.0** (Attribution-NonCommercial-
ShareAlike) — see [`LICENSE`](LICENSE). In short: free to use, modify, and redistribute
for research/non-commercial purposes with attribution, and derivatives must carry the
same license; **not licensed for commercial use**.

`model/pahelix/` is a trimmed subset vendored from
[PaddlePaddle/PaddleHelix](https://github.com/PaddlePaddle/PaddleHelix). This matches
the license PaddleHelix's own repository currently publishes at its root. Note that
some individual vendored files still carry an older Apache-2.0 header comment from
when they were originally written (2021) — that header predates PaddleHelix's
repository-wide license and is kept as-is for provenance/history; it does not
override the license actually governing redistribution of this repository and its
dependencies today, which is the CC BY-NC-SA 4.0 terms in `LICENSE`.
