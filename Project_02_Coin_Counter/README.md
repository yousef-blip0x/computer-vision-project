# Project 02 — Egyptian Currency Coin Counter & Sorter

**Course:** CSE381 – Computer Vision  
**Tools:** Python, OpenCV, NumPy

## Overview
Detect circular coin-like objects in an overhead image, estimate their radii, group them into configurable size classes, and calculate an illustrative total. A synthetic example is generated automatically if `images/coins_demo.jpg` is missing.

> **Important:** The bundled pixel-radius classes are synthetic demonstration settings, not verified Egyptian currency specifications. For real coins, photograph them from directly above and recalibrate the radius ranges using a known reference object. Do not treat this demo as a financial counting device.

## Pipeline
1. Gaussian blur reduces high-frequency noise.
2. Hough Circle Transform detects circular candidates.
3. Radius intervals assign candidates to configured classes.
4. The program annotates detections and totals counts/value.
5. Contour circularity provides an alternative detector.

## Creativity / Alternatives
- Switch between Hough circles and contour/circularity detection using `--method`.
- Edit `coin_config.json` to calibrate size bins for a real image.
- Unknown radii remain labelled Unknown instead of being silently misclassified.

## Run
```powershell
python main.py
python main.py --method contours
python main.py --image images/my_coins.jpg --method hough
```
The first run creates `images/coins_demo.jpg` if it is missing. Results are saved in `output/`.

## Input guidance
Use separated, non-overlapping coins on a plain background, with the camera parallel to the surface. Avoid glare and strong shadows. A reference object/known diameter is required before interpreting pixel radii as physical sizes.

## Demonstration
Run the program to generate the annotated output:

![Hough circle coin detections](output/coin_counter_hough.jpg)

![Contour-based alternative](output/coin_counter_contours.jpg)

## Limitations
Coin radius changes with camera distance and perspective. Similar-sized denominations, worn edges, overlapping coins, and reflections can reduce accuracy. The included generated coins are a reproducible algorithm test, not real coin photographs.

## Learning reflection
This project demonstrates how geometric primitives, Hough voting, contour circularity, calibration, and explicit uncertainty labels can be combined in a classical vision pipeline.
