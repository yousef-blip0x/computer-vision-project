# Project 03 — Panorama Stitcher

**Course:** CSE381 – Computer Vision  
**Tools:** Python, OpenCV, NumPy

## Overview
Combine overlapping views into a wider panorama using local feature detection, descriptor matching, RANSAC homography estimation, perspective warping, and overlap blending. A deterministic synthetic three-view scene is generated automatically when sample images are missing.

## Pipeline
1. Detect SIFT keypoints/descriptors (or ORB in the alternative mode).
2. Match adjacent views with a brute-force matcher and Lowe ratio test.
3. Estimate the projective transformation with RANSAC.
4. Warp both views onto a common canvas.
5. Blend overlapping pixels and repeat for the next view.

## Creativity / Alternative
Run `--method orb` to compare ORB binary descriptors with SIFT floating-point descriptors. The implementation accepts three or more ordered input images.

## Run
```powershell
python main.py
python main.py --method orb
python main.py --images images/left.jpg images/center.jpg images/right.jpg
```
If the default views do not exist, `sample_data.py` generates three overlapping synthetic views. Output: `output/panorama_sift.jpg` or `output/panorama_orb.jpg`.

## Demonstration
![SIFT panorama result](output/panorama_sift.jpg)

![ORB panorama alternative](output/panorama_orb.jpg)

## Capture guidance
For real scenes, take 3+ photos from the same position with roughly 30–50% overlap. Avoid moving objects and large parallax; keep exposure and focus consistent.

## Observed demo result

On the generated three-view sample, SIFT matching produced 141/353 and 117/303 RANSAC inliers for the two joins (258/656 combined). ORB produced 553/980 and 405/708 (958/1,688 combined). These are sample-specific inlier counts, not a general panorama-quality benchmark.

## Limitations
Feature-poor images, repeated patterns, moving subjects, severe parallax, or low overlap can make homography estimation fail. The synthetic sample validates the pipeline, not performance on every real scene.

## Learning reflection
This project demonstrates why feature matching needs outlier rejection and why a homography is effective for approximately planar scenes or camera rotation about a common center.
