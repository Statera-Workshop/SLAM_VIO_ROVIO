# SLAM_VIO_ROVIO

**PAI-SG Phase 11 `ROVIO` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| ROVIO | `state_spatial.localization_odometry` | non_learning | not_applicable | pass | 0.955 | 5 / 5 |

## Method

Robocentric iterated Kalman filter whose measurements are the brightness values of small patches. Reference: an estimator that never moves; minimum 0.90 (position error below 10 % of the size of the path).

Paper: Bloesch, Omari, Hutter & Siegwart, Robust visual inertial odometry using a direct EKF-based approach, IROS 2015

### Step by step

```text
ROVIO - robust visual-inertial odometry with a direct EKF (Bloesch, Omari, Hutter, Siegwart, IROS 2015; IJRR 2017).

No key-point matching and no optimisation window: the brightness values of small patches are the measurement of a Kalman filter.
  1. ROBOCENTRIC state: every landmark is stored in the CAMERA frame as bearing vector + inverse distance. A new landmark starts with
     a precise bearing and an almost unknown distance; no delayed initialisation is needed.
  2. Prediction: gyroscope and accelerometer move the camera, so all bearings and distances move the other way.
  3. Update: a patch taken at the first sight is compared with the image at the predicted place. Residual = brightness difference,
     Jacobian = image gradient x projection. The update is ITERATED, because the image is not linear.
  4. A QR decomposition turns the 128 brightness values of a patch into a 2-number residual.
Simplifications: camera and IMU share one frame, patches are not warped but are taken anew when the view has changed.
Error state: p, v (camera frame), phi (rotation), ba, bw, then for every landmark 2 numbers for the bearing and 1 for the inverse distance.
```

Read `code/slam_rovio.py` from top to bottom: the functions follow these steps. `code/slam_core.py` holds the common tools (rotations, projection, bundle adjustment, simulated room); `code/slam_run.py` only computes the score.

## Results

Data: simulated textured room (ray-cast grey images 320x240 with noise), smooth camera path with known ground truth, new room and noise for every seed; simulated IMU.

Value: 1 - ATE / ATE of the reference; ATE = RMS position error after alignment.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cpu_sl_rovio` | 0.955 | 0.000 | 0.900 | - | pass |
| 778 | `cpu_sl_rovio_s778` | 0.935 | 0.000 | 0.900 | - | pass |
| 779 | `cpu_sl_rovio_s779` | 0.909 | 0.000 | 0.900 | - | pass |
| 780 | `cpu_sl_rovio_s780` | 0.964 | 0.000 | 0.900 | - | pass |
| 781 | `cpu_sl_rovio_s781` | 0.939 | 0.000 | 0.900 | - | pass |

All 5 finished seeds: mean 0.940, range 0.909 - 0.964 (failed runs included).

![true and estimated path, seed 777](trajectory.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| ate_m | 0.0392 |
| ate_reference_m | 0.8657 |
| reference | still |
| path_points | 320 |
| seconds_per_run | 34.7 |
| landmark_updates | 6388 |
| updates_rejected | 131 |
| gyro_bias_error | 0.0009 |
| acc_bias_error | 0.0252 |
| ate_imu_only_m | 26.6655 |
| peak_vram_gb | 0.0 |

</details>

This is a compact re-implementation written to UNDERSTAND the algorithm, not the official code. It was tested only on simulated data with known ground truth; nothing here says how the official system performs on real sequences, and the speed is that of a study file in Python. The code was written and debugged with the simulated seeds 777-779, so a pass on them shows that the implementation works; seeds 780 and 781 were not used during development. Left out or simplified: camera and IMU share one frame; patches are taken anew instead of being warped.

S rule: completed, finite output, the repeated run gives the same result, value >= minimum (fixed before the run). Nothing is trained.

## Weights

No weights are released: the algorithm has none.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python slam_run.py --model rovio --name cpu_sl_rovio
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
