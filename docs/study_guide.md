# PointPillars — How It Works

A plain-language guide to the algorithm and how this ROS 2 package implements it.

---

## What is PointPillars?

PointPillars is a neural network that detects 3D objects — cars, pedestrians, cyclists —
directly from raw LiDAR point clouds. Published by Lang et al. in 2019, it became one of
the most widely used baselines in autonomous driving because it runs in real time (over
20 Hz on a mid-range GPU) while matching the accuracy of much slower methods.

The key idea: instead of treating the point cloud as an expensive 3D voxel grid or a slow
unordered set of points, PointPillars groups points into vertical columns called **pillars**
and encodes each column into a fixed-size feature vector. This turns an irregular 3D cloud
into a regular 2D feature map that a standard 2D CNN can process efficiently.

---

## Algorithm — 5 Steps

```
Raw LiDAR points (x, y, z, intensity)
         |
         v
  1. Pillarization       group points into vertical columns on the BEV grid
         |
         v
  2. Pillar Encoding     per-pillar MLP produces one feature vector per column
         |
         v
  3. Scatter to BEV      place feature vectors back on the 2D grid (C x H x W)
         |
         v
  4. Backbone + Neck     2D CNN extracts features; FPN fuses multi-scale outputs
         |
         v
  5. Detection Head      predicts box centres, sizes, yaw, class; NMS deduplicates
         |
         v
  Output: [x, y, z, length, width, height, yaw, class, score] per detected object
```

### Step 1 — Pillarization

The Bird's-Eye View (BEV) plane is divided into a regular grid. Each cell is a vertical
column (pillar) spanning the full sensor height range. Points inside each pillar are grouped
together, with a maximum of `max_num_points` (default: 32) kept per pillar. Up to
`max_voxels` non-empty pillars are processed per frame (default: 16 000).

Each point is augmented with four extra features: offset from the pillar centre (Δx, Δy),
offset from the point-cloud mean (Δz), and the pillar BEV-centre coordinates.

### Step 2 — Pillar Encoding (PillarFeatureNet)

A small shared MLP (linear → BatchNorm → ReLU) processes every point inside each pillar.
A channel-wise max-pool collapses the variable-length point set into a single fixed-size
feature vector per pillar. Output: `(N_pillars, C)` where C = 64.

### Step 3 — Scatter to BEV Map

Each pillar's feature vector is placed at its (row, col) position in the BEV grid,
producing a pseudo-image of shape `(C, H, W)`. Empty cells contain zeros.

### Step 4 — Backbone + Neck

A multi-scale 2D CNN (three stages of strided convolutions) extracts features at
progressively lower resolutions. A Feature Pyramid Network (FPN) neck upsamples and
concatenates multi-scale features into a single map fed to the detection head.

### Step 5 — Detection Head + NMS

A single-stage anchor-based head predicts boxes relative to pre-defined anchors. For KITTI,
three anchor types cover Cars, Pedestrians, and Cyclists. Each prediction includes centre
offset (x, y, z), dimensions (length, width, height), yaw angle, and class probabilities.
Non-Maximum Suppression removes duplicates above an IoU threshold.

---

## How This Package Maps the Algorithm to ROS Nodes

| Algorithm Step | ROS Node | Topics |
|---|---|---|
| Point cloud ingestion and filtering | `lidar_preprocessor_node` | `/lidar/points` → `/pointpillar/preprocessed_points` |
| Pillarization + Encoding + Backbone + Head | `pointpillar_node` | `/pointpillar/preprocessed_points` → `/pointpillar/raw_results` |
| Result format conversion | `detection_publisher_node` | `/pointpillar/raw_results` → `/pointpillar/detections` |
| Temporal smoothing | `detection_smoother_node` | `/pointpillar/detections` → `/pointpillar/detections/smoothed` |
| Visualisation | `visualization_node` | `/pointpillar/raw_results` → `/pointpillar/markers`, `/pointpillar/bev_debug` |

### Why split inference and publishing into two nodes?

`pointpillar_node` is GPU-intensive and runs on a tight callback loop.
`detection_publisher_node` does only lightweight message conversion. Separating them means
the inference loop is never stalled by publishing overhead, and the publisher can be
restarted without reloading the model weights.

### What does the smoother do?

Single-frame false positives are common in LiDAR detection. The smoother maintains tracks
using greedy BEV IoU matching. A new track must be confirmed by `min_hits` consecutive
detections before being published. A confirmed track survives `max_misses` frames without
a match before deletion. This eliminates flickering at the cost of a small latency equal
to `min_hits` frames.

---

## KITTI Dataset Context

The pretrained weights (`epoch_160.pth`) were trained on the KITTI 3D Object Detection
benchmark — a dataset of synchronized camera and LiDAR recordings from a driving platform.

KITTI uses a right-handed LiDAR coordinate frame: X forward, Y left, Z up.
Yaw angle 0 = pointing forward along X; positive = counter-clockwise.

Training point cloud range: `[0, -39.68, -3, 69.12, 39.68, 1]` metres (front hemisphere,
69 m depth). Points outside this range are removed before inference.

Three detection classes: Car (label 2), Pedestrian (label 0), Cyclist (label 1).

---

## Recommended Reading

- PointPillars: Fast Encoders for Object Detection from Point Clouds — Lang et al., CVPR 2019
  (arXiv:1812.05784)
- ROS 2 vision_msgs — message definitions used throughout this package
  (github.com/ros-perception/vision_msgs)
- KITTI 3D Object Detection Benchmark — dataset details and class definitions
