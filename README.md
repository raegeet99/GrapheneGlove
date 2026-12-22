# Graphene glove: frozen models and held-out test data

Inference-only materials for **Task-dependent cross-device generalization in
graphene strain-sensing gloves**.

## What is shared

| Task | Frozen model(s) | Released test data | Evaluation scope |
|---|---|---|---|
| Softness classification | Three CNN-ATT ONNX models (seeds 0, 1, 2) | 61 preprocessed windows, labels and archived predictions from one held-out device | Manuscript D1 / historical archive D5 |
| Sphere-diameter estimation | One CNN-ATT ONNX model | 84 preprocessed measurement windows, reference diameters, 28 triplet IDs and archived predictions | Independent sensor-pair deployment replay |

Training data, validation data, raw training recordings, training scripts,
training histories and optimizer states are **not included**. ONNX files contain
the frozen inference graph and its parameters. No model is trained by this package.

## Important scope of the test-only release

Classification used leave-one-device-out cross-validation. This release takes
only the **first** held-out device in the archived order and the three models
which excluded it from both fitting and validation. The choice was fixed before
examining its score. These 61 examples have class counts 30 rigid, 22 soft and
9 fragile. They are not training or validation inputs for the included models.
The same observations may have been source data in other cross-validation folds;
those models and the other devices' samples are not distributed here.

The released classification fold has 61/61 correct hard-voted predictions.
That is a **single-device** result and must not be presented as reproducing the
paper's six-device mean accuracy (83.84%) or its pooled 170-grasp accuracy (94.12%).

The diameter measurements come from an additional sensor pair excluded from this
model's source training. Its 84 measurement grasps form 28 median-of-three
estimates with archived MAE approximately 3.70 mm. This is the deployment replay,
**not** the nine-device cross-validation experiment with MAE 4.81 mm. Calibration
recordings are not included; the measurement inputs have already been calibrated.

## Run on a desktop CPU

Use Python 3.10 or later. From this repository's root:

```sh
python -m venv .venv
# Windows PowerShell:
.venv/Scripts/Activate.ps1
# macOS/Linux alternative:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
```

Alternatively run `.venv/Scripts/python.exe replay.py` on Windows without
activating the environment. Model inference uses ONNX Runtime's CPU provider.
No GPU, PyTorch, sensor hardware, calibration operation or training is needed.

The script first verifies `MANIFEST.sha256`, loads each model, performs inference,
compares logits/predictions with the archived reference values, and writes:

- `results/classification_predictions.csv`
- `results/diameter_single_predictions.csv`
- `results/diameter_triplet_predictions.csv`
- `results/report.json`

Integrity-only check: `python replay.py --verify-only`.

The submitted input tensors are the final model inputs. Classification inputs
are already channel-merged and standardized within each window. Diameter inputs
are already reference-scaled and source-standardized. Feed them directly to the
models; applying preprocessing again changes the experiment. For diameter,
convert the standardized network output to millimeters as `25 * output + 95`.

`diameter_targets_mm.npy` contains ground truth. In contrast,
`diameter_expected_predictions_mm.npy` contains archived model outputs used for
conversion/parity checking; it is not a source of ground-truth labels.

## Files and audit

- `models/`: four frozen ONNX model files.
- `test_data/`: selected model inputs, test labels and reference predictions only.
- `metadata/model_config.json`: input/output conventions and model selection.
- `metadata/test_isolation_audit.json`: training/validation exclusion checks.
- `metadata/provenance.json`: hashes and archive provenance without local paths.
- `verification/`: expected metrics and the packaging-time CPU validation report.

The classification packaging audit verifies disjoint test/fitting/validation
indices for all three models, and also checks exact preprocessed-window hashes.
The diameter audit compares all 84 original measurement file paths and content
hashes against the 658-record source-training corpus. Both checks found zero
overlap. The underlying training samples are not copied into this release.

Validation demonstrates numerical replay on a desktop CPU. It does not constitute
an RK3588 latency measurement, full six-fold/nine-fold reproduction, or a new
prospective data-collection experiment. This release supports evaluation of the
included frozen models; full model retraining is outside its scope.
