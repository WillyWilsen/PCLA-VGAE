# PCLA-VGAE

Code for the paper **"Property-Conditioned Graph Generation with Periodic Decoding and Finite-Element Selection for Inverse Design of Lattice Metamaterials"** (submitted to *Engineering Applications of Artificial Intelligence*).

Property-Conditioned Lattice-Aware Variational Graph Autoencoder for the topology of periodic mechanical metamaterials (strut lattices).

Given the node positions of a unit cell, its lattice geometry and a target set of effective elastic properties (E, G, ν), PCLA-VGAE predicts which node pairs are connected by struts. It can also reconstruct a known topology.

- **Condition encoder:** property MLP and lattice MLP with linear fusion.
- **Context encoder:** GCN on a kNN graph of the nodes, with node boundary types.
- **Conditional prior and posterior:** a conditional VAE.
- **Edge decoder (pair-update):** single-pass message passing with explicit node-pair states (`PairUpdateDecoder` in `model.py`, 3 layers): node messages are aggregated over the kNN graph and over a learned soft graph, pair states are updated from their two nodes, and a degree head predicts the strut count per node.
- **Periodic-aware decoding:** tie and closure of periodic copies, strut budget, and dangle and connectivity repair. Every decoded cell is periodic-consistent and connected. The decoder is chosen on validation among the variants that keep every validation cell valid.
- **Optional FE selection:** candidates are scored with a periodic Euler-Bernoulli beam finite-element solver, and the one closest to the target is kept (best-of-K and FE-guided refinement).

An MLP pair decoder (`--decoder mlp`) is kept as an ablation; checkpoints without the `decoder` key load with it.

Baselines from Khanghah et al. (ASME JCISE 25(2) 021003, 2025) are re-implemented in `baselines/`: DVGAE and a ByT5 edge predictor. `baselines/edge_diffusion.py` adds a conditional discrete edge-diffusion model (DiGress-style, edges only) with the same inputs as PCLA-VGAE.

## Code overview

| Part | Files |
|---|---|
| Model and training | `model.py`, `train.py`, `retrain_like.py`, `data.py`, `inference.py` |
| Periodic-aware decoding and validity | `decoding.py`, `topology.py`, `metamatbench.py`, `select_decoder.py`, `validity.py` |
| Beam finite elements and FE selection | `fe_beam.py`, `fe_metrics.py`, `fe_search.py`, `fe_selection.py` |
| Evaluation pipeline | `run_pipeline.py`, `evaluate.py`, `export_predictions.py`, `predictions.py`, `evaluate_predictions.py`, `compare_seeds.py`, `seeds_summary.py`, `result_stats.py` |
| Baselines | `baselines/dvgae.py`, `baselines/byt5_edges.py`, `baselines/edge_diffusion.py`, `baseline_periodic_decoding.py` |
| Analyses in the paper | `significance.py`, `equivalence.py`, `selection_analysis.py`, `controllability.py`, `guided_control.py`, `search_control.py`, `novelty.py`, `leakage.py`, `diversity.py`, `fe_label_agreement.py`, `benchmark_cost.py`, `ablation_summary.py` |
| Visualisation | `visualize.py`, `make_viewer.py`, `viewer_template.html` |
| Kaggle notebooks | `notebooks/` |

## Installation

Python 3.10 or newer (tested with 3.11; library versions in `requirements.txt`). Install a PyTorch build for your platform first (see pytorch.org), then:

```bash
pip install -r requirements.txt
```

The dataset ([`cjpcool/metamaterial-MetaModulus`](https://huggingface.co/datasets/cjpcool/metamaterial-MetaModulus)) is downloaded from the Hugging Face Hub on first use. The split is 8,000 training, 2,000 validation and the rest for test, fixed by the seed.

## Quick check

```bash
python train.py --run-name pcla_vgae_seed42 --seed 42 --smoke-test
```

## Training

```bash
python train.py --run-name pcla_vgae_seed42 --seed 42 --resume
```

The defaults train PCLA-VGAE as described above: pair-update decoder, 50 epochs, learning rate 1e-3 up to epoch 30 and then a cosine decay to 1e-5, checkpoint selection on 500 validation graphs (about 10.5 h on a T4 GPU, one seed per GPU). `--resume` continues from `last.pt`; `notebooks/kaggle_train.ipynb` trains two seeds in parallel.

Repeating a run with another seed and exactly the same settings (reads the configuration stored in the checkpoint; the epoch count is not stored):

```bash
python retrain_like.py --source experiments/abl_condition_noproperty_20ep_seed42/best.pt --seed 43 --epochs 20 --run-name abl_condition_noproperty_20ep_seed43
```

MLP-decoder ablation with its original schedule: `--decoder mlp --epochs 60 --lr-decay-start -1 --limit-valid 0`.

Ablation switches:

| Flag | Effect |
|---|---|
| `--condition {both,property,lattice,none}` | inputs of the condition encoder |
| `--node-features xyz` | no node boundary type |
| `--prior standard` | fixed N(0, I) prior instead of the learned conditional prior |
| `--no-degree-head` | no degree head; the strut budget uses the expected degree |
| `--decoder mlp` | MLP pair decoder instead of the pair-update decoder |
| `--prop-weight w` | property loss on the generated structure (0 in the final model) |
| `--init-from ckpt` | fine-tune from another checkpoint |

## Evaluation of a trained model

```bash
python run_pipeline.py --checkpoint experiments/pcla_vgae_seed42/best.pt --workers 6
```

The pipeline runs these steps in order and skips steps whose output already exists:

| Step | Script | Output |
|---|---|---|
| 1 | `evaluate.py` | threshold decoding and condition-shuffle tests |
| 2 | `select_decoder.py` | decoder chosen on validation (periodic decoding) |
| 3 | `validity.py` | MetamatBench validity (Conn, DR) |
| 4 | `fe_selection.py` | beam-FE evaluation and best-of-K selection on 500 test graphs |
| 5 | `result_stats.py` | bias, tolerance bands, Wilcoxon tests, bootstrap intervals |
| 6 | `export_predictions.py` | structures in the common prediction format |

To combine seeds:

```bash
python seeds_summary.py --runs experiments/pcla_vgae_seed42 experiments/pcla_vgae_seed43 experiments/pcla_vgae_seed44 --out experiments/seeds_summary.json
```

## Baselines

```bash
# DVGAE (paper settings); --encoder-edges none = generation from nodes only
python baselines/dvgae.py train --run-name dvgae_rec_seed42 --seed 42 --encoder-edges true
python baselines/dvgae.py predict --checkpoint experiments/dvgae_rec_seed42/best.pt

# DVGAE with weighted BCE (stronger variant)
python baselines/dvgae.py train --run-name dvgae_rec_seed42_wbce --seed 42 --encoder-edges true --pos-weight balanced

# ByT5 edge predictor; --condition properties adds the target properties and lattice to the input
python baselines/byt5_edges.py train --run-name byt5_cond_seed42 --seed 42 --condition properties --epochs 3 --gradient-checkpointing --resume
python baselines/byt5_edges.py predict --run-dir experiments/byt5_cond_seed42 --limit 500

# Conditional edge diffusion (same inputs as PCLA-VGAE), trained with the same schedule as PCLA-VGAE;
# writes sampled, threshold and periodic-decoded predictions (1 sampling step is the best setting)
python baselines/edge_diffusion.py train --run-name ediff50_seed42 --seed 42 --epochs 50 --lr-decay-start 30
python baselines/edge_diffusion.py predict --checkpoint experiments/ediff50_seed42/best.pt --sample-steps 1
python baselines/edge_diffusion.py diagnose --checkpoint experiments/ediff50_seed42/best.pt   # F1 vs. sampling steps
```

ByT5 takes about 4 h per epoch on a T4. `notebooks/kaggle_diffusion.ipynb` trains and evaluates the edge-diffusion baseline for three seeds. `notebooks/kaggle_baselines.ipynb` runs all baselines on two GPUs. It stops before the Kaggle time limit and resumes in the next session.

## Comparing methods on the same test graphs

Every method is written in one prediction format (`predictions.py`) and scored by the same code:
- topology: link accuracy, precision, recall, F1, strut ratio;
- validity: Conn, DR, Conn_p, DR_p, periodic consistency;
- one beam-FE evaluation per structure against FE(ground truth).

```bash
python evaluate_predictions.py --seed 42 \
  --predictions "PCLA-VGAE generation=experiments/pcla_vgae_seed42/predictions/pcla_vgae_gen.npz" \
                "DVGAE nodes only t val=experiments/dvgae_nodes_seed42/predictions/dvgae_nodes_tuned.npz" \
                "ByT5 + condition=experiments/byt5_cond_seed42/predictions/byt5_cond.npz" \
  --reference experiments/pcla_vgae_seed42/fe_selection/reference_fe.npz \
  --fe-results experiments/pcla_vgae_seed42/fe_selection/sample_fe_properties.npz \
  --workers 6 --out-dir experiments/results/comparison/seed42

python result_stats.py --runs c=experiments/results/comparison/seed42/fe_properties.npz \
  --pairs "c:PCLA-VGAE generation,c:ByT5 + condition" --out-dir experiments/results/comparison/seed42/stats

python compare_seeds.py --tables experiments/results/comparison/seed42/comparison.json experiments/results/comparison/seed43/comparison.json experiments/results/comparison/seed44/comparison.json --out experiments/results/comparison/3seeds
```

## Further analyses

```bash
# ablation table (needs steps 1, 2 and 6 for every ablation run)
python ablation_summary.py --runs "Full=experiments/abl_condition_full_20ep_seed42" "No property=experiments/abl_condition_noproperty_20ep_seed42" --decoding-from experiments/pcla_vgae_seed42 --out experiments/results/ablation/summary

# model candidates vs. retrieval in the FE-based selection (reads the FE cache only)
python selection_analysis.py --runs experiments/pcla_vgae_seed42 experiments/pcla_vgae_seed43 experiments/pcla_vgae_seed44

# uniqueness and novelty of generated topologies against the training set
python novelty.py --seed 42 --predictions "PCLA-VGAE=experiments/pcla_vgae_seed42/predictions/pcla_vgae_gen.npz" --out experiments/results/novelty/novelty_seed42.json

# results on test graphs whose topology does / does not occur in training
python leakage.py --seeds 42 43 44 --predictions "PCLA-VGAE=experiments/pcla_vgae_seed{s}/predictions/pcla_vgae_gen.npz" --fe "PCLA-VGAE=experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz" --out experiments/results/leakage

# equivalence (TOST) between two methods, margins of 5 % and 10 % in log10
python equivalence.py --seeds 42 43 44 --margins 0.0212 0.0414 --a "PCLA-VGAE hybrid 200=experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz:model_hyb200" --b "diffusion hybrid 200=experiments/ediff50_seed{s}/fe_selection/sample_fe_properties.npz:model_hyb200" --out experiments/results/equivalence

# diversity of the candidate pools; agreement of the beam FE with the dataset labels
python diversity.py --limit 200 --K 20 --pools prior density --fe --workers 4 --pcla "PCLA-VGAE=experiments/pcla_vgae_seed42/best.pt" --diffusion "Edge diffusion=experiments/ediff50_seed42/best.pt" --out experiments/results/diversity
python fe_label_agreement.py --runs "experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz" --seeds 42 43 44 --out experiments/results/fe_label_agreement

# periodic-aware decoding applied to the baselines
python baseline_periodic_decoding.py --seed 42 --dvgae "dvgae_nodes=experiments/dvgae_nodes_seed42/best.pt" --edges "byt5_cond=experiments/byt5_cond_seed42/predictions/byt5_cond.npz" --out-dir experiments/results/baseline_periodic/predictions_seed42
```

`REPRODUCE.md` lists every command behind the tables and figures of the paper.

Controllability, FE budget and cost:

```bash
# does the generated structure follow a changed target (nodes and lattice kept, target x0.5 ... x2)?
python controllability.py --mode iso --limit 200 --workers 6 --pcla "PCLA-VGAE=experiments/pcla_vgae_seed42/best.pt" --diffusion "Edge diffusion=experiments/ediff50_seed42/best.pt" --out experiments/results/controllability/generator_seed42
# the same with surrogate guidance of the latent and an FE search (what is physically reachable)
python guided_control.py --checkpoint experiments/pcla_vgae_seed42/best.pt --mode iso --limit 200 --search-limit 60 --workers 6 --out experiments/results/controllability/guided_seed42
# generator + FE search: control as a function of the FE budget, several seeds
python search_control.py --seeds 42 43 44 --limit 60 --workers 6 --pcla "PCLA-VGAE=experiments/pcla_vgae_seed{s}/best.pt" --diffusion "Edge diffusion=experiments/ediff50_seed{s}/best.pt" --out experiments/results/controllability/fe_search_3seeds
# FE selection with the diffusion model as candidate generator (same candidate rules)
python fe_selection.py --generator diffusion --checkpoint experiments/ediff50_seed42/best.pt --reference experiments/pcla_vgae_seed42/fe_selection/reference_fe.npz --limit 500 --workers 6
# paired per-graph tests between two methods, pooled over seeds
python significance.py --seeds 42 43 44 --a "PCLA-VGAE hybrid 200=experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz:model_hyb200" --b "diffusion hybrid 200=experiments/ediff50_seed{s}/fe_selection/sample_fe_properties.npz:model_hyb200" --out experiments/results/significance
# parameters, generation time and FE time per structure
python benchmark_cost.py --limit 200 --pcla "PCLA-VGAE=experiments/pcla_vgae_seed42/best.pt" --diffusion "Edge diffusion=experiments/ediff50_seed42/best.pt" --out experiments/results/cost
```

Notebooks (`notebooks/`): `kaggle_train` (PCLA-VGAE, two seeds in parallel), `kaggle_baselines` (DVGAE, ByT5), `kaggle_diffusion` (edge diffusion, same schedule as PCLA-VGAE), `kaggle_diagnose_steps` (diffusion sampling steps), `kaggle_ablation` (ablations of PCLA-VGAE), `kaggle_property_finetune` (fine-tuning with the property loss), `kaggle_retrain_seeds` (repeat seed-42 ablations on seeds 43 and 44 with `retrain_like.py`).

## Visualisation and export

```bash
python visualize.py --checkpoint experiments/pcla_vgae_seed42/best.pt --mode generation --select best median worst --report
# interactive 3D viewer (one HTML file), reconstruction / generation toggle
python make_viewer.py --checkpoint experiments/pcla_vgae_seed42/best.pt --select best median worst --select-mode generation

```

## Beam FE solver

`fe_beam.py` computes the effective stiffness of a periodic strut lattice.

- **Elements and boundary conditions:** 3D Euler-Bernoulli frame elements with 6 DOF per node, and periodic boundary conditions.
- **Load cases:** six unit macro strains. The periodic DOFs are condensed to give the homogenised stiffness C<sup>H</sup>.
- **Material and density:** base material E<sub>s</sub> = 1 and ν<sub>s</sub> = 0.3, at relative density 1 %.
- **Outputs:** E<sub>i</sub> = 1/S<sub>ii</sub>, G = 1/S<sub>44</sub>, 1/S<sub>55</sub>, 1/S<sub>66</sub>, and ν<sub>ij</sub> = -S<sub>ji</sub>/S<sub>ii</sub>, with S = (C<sup>H</sup>)<sup>-1</sup>.

This follows the protocol of Lumpe and Stankovic (PNAS 118(7), 2021) that produced the dataset labels. Recomputing the ground-truth cells of 1,500 test graphs (seeds 42-44) reproduces all six moduli within 1.2 % for 94.3 % of the graphs (median factor ×1.0011, R² of log moduli 0.97-0.99; `fe_label_agreement.py`). Evaluation always compares against FE(ground truth), so differences between solvers cancel out.

## Folder layout

```
experiments/
  <run>/                      one trained model per folder: best.pt, history.json, predictions/,
                              decoder/, evaluation/, validity/, fe_selection/, stats/
                              (pcla_vgae_seed42, ediff50_seed42, dvgae_nodes_seed42, abl_mlpdec_seed42, ...)
  results/
    comparison/               all methods on the same test graphs (seed42, seed43, seed44, 3seeds, byt5_seed42)
    baseline_periodic/        periodic-aware decoding applied to DVGAE and ByT5 (predictions_seed*, dvgae_*, byt5_seed42)
    ablation/                 property-target ablation (property_*), fine-tuning with the property loss, other ablations
    significance/             paired Wilcoxon tests, PCLA-VGAE vs edge diffusion
    equivalence/              TOST equivalence tests
    sampling_steps/           edge diffusion with 1 and 100 sampling steps
    controllability/          generator only, surrogate guidance, generator + FE search
    leakage/  novelty/  diversity/  cost/  fe_label_agreement/  selection_analysis.json
```

## Data and trained models

- Code release v1.0.0: [10.5281/zenodo.25181228](https://doi.org/10.5281/zenodo.25181228)
- Checkpoints, predictions and result files (the `experiments/` folder): [10.5281/zenodo.25181339](https://doi.org/10.5281/zenodo.25181339)

## Citation

To be added after publication.

## License

MIT, see `LICENSE`.
