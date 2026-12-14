# Reproducing the paper

Commands are written for bash; in PowerShell use a backtick instead of `\` and `foreach ($s in 42,43,44) { ... }` instead of the bash loop.
`{s}` inside a quoted argument is replaced by the seed by the script itself. All runs use seeds 42, 43 and 44
(each seed is its own random train / validation / test split). Beam-FE results use `fe_beam.py` with `FE_VERSION = 2`;
cached reference files from another solver version are recomputed automatically.

Trained models, predictions and result files are on Zenodo (see README); with them, steps 1 and 2 can be skipped.

## 1. Training (GPU)

The settings of every released run are stored in its checkpoint. `python retrain_like.py --source <run>/best.pt --seed <s> --epochs <n> --run-name <name> --dry-run` prints the exact `train.py` command, which is the reference if a line below differs.

```bash
for s in 42 43 44; do
  python train.py --run-name pcla_vgae_seed$s --seed $s
  python baselines/edge_diffusion.py train --run-name ediff50_seed$s --seed $s --epochs 50 --lr-decay-start 30
  python baselines/dvgae.py train --run-name dvgae_rec_seed$s --seed $s --encoder-edges true
  python baselines/dvgae.py train --run-name dvgae_nodes_seed$s --seed $s --encoder-edges none
  python baselines/dvgae.py train --run-name dvgae_rec_seed${s}_wbce --seed $s --encoder-edges true --pos-weight balanced
  python baselines/dvgae.py train --run-name dvgae_nodes_seed${s}_wbce --seed $s --encoder-edges none --pos-weight balanced
  # ablations with three seeds
  python train.py --run-name abl_mlpdec_seed$s --seed $s --decoder mlp --epochs 60 --lr-decay-start -1 --limit-valid 0
  python train.py --run-name abl_30ep_seed$s --seed $s --epochs 30 --lr-decay-start -1
done
# ByT5 (seed 42 only, ~4 h per epoch on a T4)
python baselines/byt5_edges.py train --run-name byt5_nodes_seed42 --seed 42 --epochs 3 --gradient-checkpointing --resume
python baselines/byt5_edges.py train --run-name byt5_cond_seed42 --seed 42 --condition properties --epochs 3 --gradient-checkpointing --resume
```

Property-target ablation (20 epochs; seed 42 defines the settings, seeds 43 and 44 copy them):

```bash
python train.py --run-name abl_condition_full_20ep_seed42 --seed 42 --epochs 20 --lr-decay-start 10
python train.py --run-name abl_condition_noproperty_20ep_seed42 --seed 42 --epochs 20 --lr-decay-start 10 --condition lattice
for s in 43 44; do for v in full noproperty; do
  python retrain_like.py --source experiments/abl_condition_${v}_20ep_seed42/best.pt --seed $s --epochs 20 --run-name abl_condition_${v}_20ep_seed$s
done; done
```

Check the stored settings with `retrain_like.py ... --dry-run`. Fine-tuning with the property loss (seed 42):
`python train.py --run-name abl_property_finetune_w1_seed42 --seed 42 --init-from experiments/pcla_vgae_seed42/best.pt --prop-weight 1 --epochs 15` (and `--prop-weight 3`). The fine-tuning runs of the paper ran for 15 epochs on top of the 50-epoch model.

## 2. Predictions and evaluation per run

```bash
for s in 42 43 44; do
  python run_pipeline.py --checkpoint experiments/pcla_vgae_seed$s/best.pt --workers 4         # steps 1-6
  python baselines/edge_diffusion.py predict --checkpoint experiments/ediff50_seed$s/best.pt --sample-steps 1
  python baselines/edge_diffusion.py predict --checkpoint experiments/ediff50_seed$s/best.pt  # 100 sampling steps
  for r in dvgae_rec_seed$s dvgae_nodes_seed$s dvgae_rec_seed${s}_wbce dvgae_nodes_seed${s}_wbce; do
    python baselines/dvgae.py predict --checkpoint experiments/$r/best.pt
  done
  for r in abl_mlpdec_seed$s abl_30ep_seed$s abl_condition_full_20ep_seed$s abl_condition_noproperty_20ep_seed$s; do
    python run_pipeline.py --checkpoint experiments/$r/best.pt --only 2 6
  done
done
python baselines/byt5_edges.py predict --run-dir experiments/byt5_nodes_seed42 --limit 500
python baselines/byt5_edges.py predict --run-dir experiments/byt5_cond_seed42 --limit 500
```

## 3. Beam-FE selection (best-of-K, hybrid) and its statistics

```bash
for s in 42 43 44; do
  python fe_selection.py --checkpoint experiments/pcla_vgae_seed$s/best.pt --limit 500 --workers 4
  python fe_selection.py --generator diffusion --checkpoint experiments/ediff50_seed$s/best.pt \
    --reference experiments/pcla_vgae_seed$s/fe_selection/reference_fe.npz --limit 500 --workers 4
  python result_stats.py --runs r=experiments/ediff50_seed$s/fe_selection \
    --pairs "r:mix_best50,r:transfer_best50" "r:mix_best20,r:transfer_best20" "r:model_best50,r:transfer_best50" \
    --out-dir experiments/ediff50_seed$s/stats
done
P="experiments/pcla_vgae_seed{s}/fe_selection/sample_fe_properties.npz"
D="experiments/ediff50_seed{s}/fe_selection/sample_fe_properties.npz"
python significance.py --seeds 42 43 44 \
  --a "PCLA-VGAE gen=$P:model_best1" "PCLA-VGAE best-50=$P:model_best50" "PCLA-VGAE hybrid 200=$P:model_hyb200" \
  --b "diffusion gen=$D:model_best1" "diffusion best-50=$D:model_best50" "diffusion hybrid 200=$D:model_hyb200" \
  --out experiments/results/significance
python equivalence.py --seeds 42 43 44 --margins 0.0212 0.0414 \
  --a "PCLA-VGAE gen=$P:model_best1" "PCLA-VGAE best-50=$P:model_best50" "PCLA-VGAE hybrid 200=$P:model_hyb200" \
  --b "diffusion gen=$D:model_best1" "diffusion best-50=$D:model_best50" "diffusion hybrid 200=$D:model_hyb200" \
  --out experiments/results/equivalence
python selection_analysis.py --runs experiments/pcla_vgae_seed42 experiments/pcla_vgae_seed43 experiments/pcla_vgae_seed44
python fe_label_agreement.py --runs "$P" --seeds 42 43 44 --out experiments/results/fe_label_agreement
```

## 4. Comparison of all methods on the same test graphs

```bash
for s in 42 43 44; do
  python evaluate_predictions.py --seed $s --predictions \
    "PCLA-VGAE reconstruction=experiments/pcla_vgae_seed$s/predictions/pcla_vgae_rec.npz" \
    "PCLA-VGAE generation=experiments/pcla_vgae_seed$s/predictions/pcla_vgae_gen.npz" \
    "DVGAE reconstruction t val=experiments/dvgae_rec_seed$s/predictions/dvgae_rec_tuned.npz" \
    "DVGAE nodes only t val=experiments/dvgae_nodes_seed$s/predictions/dvgae_nodes_tuned.npz" \
    "DVGAE wBCE reconstruction t val=experiments/dvgae_rec_seed${s}_wbce/predictions/dvgae_rec_tuned.npz" \
    "DVGAE wBCE nodes only t val=experiments/dvgae_nodes_seed${s}_wbce/predictions/dvgae_nodes_tuned.npz" \
    "Edge diffusion=experiments/ediff50_seed$s/predictions/edge_diffusion_gen_periodic_k1.npz" \
    "Edge diffusion sampled=experiments/ediff50_seed$s/predictions/edge_diffusion_gen_sampled_k1.npz" \
    --reference experiments/pcla_vgae_seed$s/fe_selection/reference_fe.npz \
    --fe-results experiments/pcla_vgae_seed$s/fe_selection/sample_fe_properties.npz \
    --workers 4 --out-dir experiments/results/comparison/seed$s
done
python compare_seeds.py --tables experiments/results/comparison/seed4{2,3,4}/comparison.json --out experiments/results/comparison/3seeds
python evaluate_predictions.py --seed 42 --predictions \
  "PCLA-VGAE=experiments/pcla_vgae_seed42/predictions/pcla_vgae_gen.npz" \
  "Edge diffusion=experiments/ediff50_seed42/predictions/edge_diffusion_gen_periodic_k1.npz" \
  "ByT5 + condition=experiments/byt5_cond_seed42/predictions/byt5_cond.npz" \
  "ByT5 nodes only=experiments/byt5_nodes_seed42/predictions/byt5_nodes.npz" \
  --reference experiments/pcla_vgae_seed42/fe_selection/reference_fe.npz --workers 4 --out-dir experiments/results/comparison/byt5_seed42
```

Sampling steps of the edge diffusion (1 vs 100):

```bash
for s in 42 43 44; do
  python evaluate_predictions.py --seed $s --predictions \
    "Diffusion periodic 1 step=experiments/ediff50_seed$s/predictions/edge_diffusion_gen_periodic_k1.npz" \
    "Diffusion periodic 100 steps=experiments/ediff50_seed$s/predictions/edge_diffusion_gen_periodic.npz" \
    --reference experiments/pcla_vgae_seed$s/fe_selection/reference_fe.npz --workers 4 --out-dir experiments/results/sampling_steps/seed$s
done
python compare_seeds.py --tables experiments/results/sampling_steps/seed4{2,3,4}/comparison.json --out experiments/results/sampling_steps/3seeds
```

Periodic-aware decoding applied to the baselines:

```bash
python baseline_periodic_decoding.py --seed 42 \
  --dvgae "dvgae_nodes=experiments/dvgae_nodes_seed42/best.pt" "dvgae_wbce_nodes=experiments/dvgae_nodes_seed42_wbce/best.pt" \
  --edges "byt5_nodes=experiments/byt5_nodes_seed42/predictions/byt5_nodes.npz" "byt5_cond=experiments/byt5_cond_seed42/predictions/byt5_cond.npz" \
  --out-dir experiments/results/baseline_periodic/predictions_seed42
for s in 43 44; do
  python baseline_periodic_decoding.py --seed $s \
    --dvgae "dvgae_nodes=experiments/dvgae_nodes_seed$s/best.pt" "dvgae_wbce_nodes=experiments/dvgae_nodes_seed${s}_wbce/best.pt" \
    --out-dir experiments/results/baseline_periodic/predictions_seed$s
done
for s in 42 43 44; do
  python evaluate_predictions.py --seed $s --predictions \
    "DVGAE=experiments/dvgae_nodes_seed$s/predictions/dvgae_nodes_tuned.npz" \
    "DVGAE + periodic decoding=experiments/results/baseline_periodic/predictions_seed$s/dvgae_nodes_periodic.npz" \
    "DVGAE wBCE=experiments/dvgae_nodes_seed${s}_wbce/predictions/dvgae_nodes_tuned.npz" \
    "DVGAE wBCE + periodic decoding=experiments/results/baseline_periodic/predictions_seed$s/dvgae_wbce_nodes_periodic.npz" \
    --reference experiments/pcla_vgae_seed$s/fe_selection/reference_fe.npz --workers 4 --out-dir experiments/results/baseline_periodic/dvgae_seed$s
done
python compare_seeds.py --tables experiments/results/baseline_periodic/dvgae_seed4{2,3,4}/comparison.json --out experiments/results/baseline_periodic/dvgae_3seeds
python evaluate_predictions.py --seed 42 --predictions \
  "ByT5=experiments/byt5_nodes_seed42/predictions/byt5_nodes.npz" \
  "ByT5 + periodic decoding=experiments/results/baseline_periodic/predictions_seed42/byt5_nodes_periodic.npz" \
  "ByT5 + condition=experiments/byt5_cond_seed42/predictions/byt5_cond.npz" \
  "ByT5 + condition + periodic decoding=experiments/results/baseline_periodic/predictions_seed42/byt5_cond_periodic.npz" \
  --reference experiments/pcla_vgae_seed42/fe_selection/reference_fe.npz --workers 4 --out-dir experiments/results/baseline_periodic/byt5_seed42
```

## 5. Ablations

```bash
for s in 42 43 44; do
  python evaluate_predictions.py --seed $s --predictions \
    "Full 50 ep=experiments/pcla_vgae_seed$s/predictions/pcla_vgae_gen.npz" \
    "Full 20 ep=experiments/abl_condition_full_20ep_seed$s/predictions/pcla_vgae_gen.npz" \
    "No property 20 ep=experiments/abl_condition_noproperty_20ep_seed$s/predictions/pcla_vgae_gen.npz" \
    --reference experiments/pcla_vgae_seed$s/fe_selection/reference_fe.npz --workers 4 --out-dir experiments/results/ablation/property_seed$s
  python evaluate_predictions.py --seed $s --predictions \
    "MLP decoder=experiments/abl_mlpdec_seed$s/predictions/pcla_vgae_gen.npz" \
    "No cosine decay=experiments/abl_30ep_seed$s/predictions/pcla_vgae_gen.npz" \
    --reference experiments/pcla_vgae_seed$s/fe_selection/reference_fe.npz --workers 4 --out-dir experiments/results/ablation/other_seed$s
done
python compare_seeds.py --tables experiments/results/ablation/property_seed4{2,3,4}/comparison.json --out experiments/results/ablation/property_3seeds
python evaluate_predictions.py --seed 42 --predictions \
  "Full 50 ep=experiments/pcla_vgae_seed42/predictions/pcla_vgae_gen.npz" \
  "Fine-tune w1=experiments/abl_property_finetune_w1_seed42/predictions/pcla_vgae_gen.npz" \
  "Fine-tune w3=experiments/abl_property_finetune_w3_seed42/predictions/pcla_vgae_gen.npz" \
  --reference experiments/pcla_vgae_seed42/fe_selection/reference_fe.npz --workers 4 --out-dir experiments/results/ablation/finetune_seed42
```

## 6. Controllability, leakage, diversity and cost

```bash
python controllability.py --mode iso --limit 200 --workers 4 \
  --pcla "PCLA-VGAE=experiments/pcla_vgae_seed42/best.pt" "MLP decoder=experiments/abl_mlpdec_seed42/best.pt" \
         "prop w1=experiments/abl_property_finetune_w1_seed42/best.pt" "prop w3=experiments/abl_property_finetune_w3_seed42/best.pt" \
  --diffusion "Edge diffusion=experiments/ediff50_seed42/best.pt" --out experiments/results/controllability/generator_seed42
python controllability.py --mode z --limit 200 --workers 4 --pcla "PCLA-VGAE=experiments/pcla_vgae_seed42/best.pt" \
  --diffusion "Edge diffusion=experiments/ediff50_seed42/best.pt" --out experiments/results/controllability/generator_seed42
for m in iso z; do
  python guided_control.py --checkpoint experiments/pcla_vgae_seed42/best.pt --mode $m --limit 200 --search-limit 60 --workers 4 --out experiments/results/controllability/guided_seed42
done
python search_control.py --seeds 42 43 44 --limit 60 --workers 4 \
  --pcla "PCLA-VGAE=experiments/pcla_vgae_seed{s}/best.pt" --diffusion "Edge diffusion=experiments/ediff50_seed{s}/best.pt" \
  --out experiments/results/controllability/fe_search_3seeds

python leakage.py --seeds 42 43 44 \
  --predictions "PCLA-VGAE=experiments/pcla_vgae_seed{s}/predictions/pcla_vgae_gen.npz" \
                "Edge diffusion=experiments/ediff50_seed{s}/predictions/edge_diffusion_gen_periodic_k1.npz" \
  --fe "PCLA-VGAE=$P" "Edge diffusion=$D" --out experiments/results/leakage
python novelty.py --seed 42 --predictions "PCLA-VGAE=experiments/pcla_vgae_seed42/predictions/pcla_vgae_gen.npz" --out experiments/results/novelty/novelty_seed42.json
python diversity.py --limit 200 --K 20 --pools prior density --fe --workers 4 \
  --pcla "PCLA-VGAE=experiments/pcla_vgae_seed42/best.pt" --diffusion "Edge diffusion=experiments/ediff50_seed42/best.pt" \
  --out experiments/results/diversity
python benchmark_cost.py --limit 200 --pcla "PCLA-VGAE=experiments/pcla_vgae_seed42/best.pt" \
  --diffusion "Edge diffusion=experiments/ediff50_seed42/best.pt" --diffusion-steps 1 100 --out experiments/results/cost
```
