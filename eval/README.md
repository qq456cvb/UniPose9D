# Benchmark Evaluation

Evaluation scripts for the four main in-domain benchmarks (**PACE**, **Omni6DPose / ROPE**,
**NOCS REAL275**, and **HouseCat6D**). All scripts load `checkpoints/last.ckpt` and
`checkpoints/config.yaml` via `infer/unipose9d_model.py` and run scoring automatically
on single-process runs. For multi-GPU sharding, pass `--total-processes N --process-id R`
and then run `--eval-only`.

## 1. PACE (Table 1)

```text
PACE/
  models/models_info.json
  test/<scene>/{rgb,depth,mask_visib,scene_camera.json,scene_gt.json,scene_gt_info.json}
```

```bash
# Single GPU
python eval/eval_pace.py --data-dir /path/to/PACE --output-csv outputs/eval/pace_pred.csv

# Sharded (rank R in 0..N-1), then merge & score
python eval/eval_pace.py --data-dir /path/to/PACE --output-csv outputs/eval/pace_pred.csv --total-processes N --process-id R
python eval/eval_pace.py --data-dir /path/to/PACE --output-csv outputs/eval/pace_pred.csv --eval-only --num-proc 16
```

## 2. Omni6DPose / ROPE (Table 2)

```text
Omni6DPose/
  ROPE/<scene>/*_{color.png,depth.exr,mask.exr,meta.json}
```

```bash
# Single GPU
python eval/eval_rope.py --data-dir /path/to/Omni6DPose --output-csv outputs/eval/rope_pred.csv

# Sharded (rank R in 0..N-1), then merge & score
python eval/eval_rope.py --data-dir /path/to/Omni6DPose --output-csv outputs/eval/rope_pred.csv --total-processes N --process-id R
python eval/eval_rope.py --data-dir /path/to/Omni6DPose --output-csv outputs/eval/rope_pred.csv --eval-only --workers 16
```

## 3. NOCS REAL275 (Table 3)

```text
NOCS/
  real_test/scene_*/*_{color,depth}.png
  segmentation_results/REAL275/results_test_scene_*_*.pkl
```

```bash
# Single GPU
python eval/eval_real275.py --data-dir /path/to/NOCS --save-dir outputs/eval/real275

# Sharded (rank R in 0..N-1), then score
python eval/eval_real275.py --data-dir /path/to/NOCS --save-dir outputs/eval/real275 --total-processes N --process-id R
python eval/eval_real275.py --save-dir outputs/eval/real275 --eval-only
```

## 4. HouseCat6D (Table 4)

```text
HouseCat6D/
  test_scene*/{intrinsics.txt,rgb/*.png,depth/*.png,instance/*.png,labels/*_label.pkl}
```

```bash
# Single GPU
python eval/eval_housecat6d.py --data-dir /path/to/HouseCat6D --save-dir outputs/eval/housecat6d

# Sharded (rank R in 0..N-1), then score
python eval/eval_housecat6d.py --data-dir /path/to/HouseCat6D --save-dir outputs/eval/housecat6d --total-processes N --process-id R
python eval/eval_housecat6d.py --save-dir outputs/eval/housecat6d --eval-only
```
