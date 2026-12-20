# Project 09 — Sports Court Line Detector & Top-Down Tactical View

**Course:** CSE381 – Computer Vision  
**Tools:** Python, OpenCV, NumPy

## Overview
Locate the court surface in a perspective photograph and transform it into a top-down tactical view. The sample generator creates a synthetic green court with perspective distortion.

## Pipeline
1. Segment the green court surface in HSV.
2. Find the largest court contour and approximate its boundary quadrilateral.
3. Estimate a homography between the detected corners and a court template.
4. Warp the image to a top-down view.
5. Run Canny and HoughLinesP on the rectified image to inspect court markings.

## Creativity / Alternative
Optionally project a manually specified player location from the original image onto the top-down court:
`python main.py --player 0.62 0.70`
The coordinates are normalized image positions (0 to 1), not automatic player detection.

## Run
```powershell
python main.py
python main.py --player 0.62 0.70
python main.py --image images/my_court_photo.jpg
```
Outputs are saved in `output/`.

## Demonstration
![Top-down sports court](output/court_top_down.jpg)

![Player projection view](output/court_player_projection.jpg)

## Observed demo result

On the generated court sample, the detected quadrilateral corners were approximately (182, 82), (821, 159), (911, 587), and (94, 547), with 79 Hough line detections in the rectified view. The manual player-projection option was also run. These are synthetic-sample results, not a benchmark on real sports footage.

## Limitations
The simple green-colour mask assumes the court is visually separable from its surroundings. Non-green courts, advertising boards, shadows, occlusion, and curved lens distortion need additional calibration or a different segmentation strategy. The player point is manually supplied.

## Learning reflection
This project demonstrates planar homography and the value of mapping a broadcast-style perspective view into a standardized coordinate system.
