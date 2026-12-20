# Project 08 — Lane Detection

**Course:** CSE381 – Computer Vision  
**Tools:** Python, OpenCV, NumPy

## Overview
Detect left and right lane boundaries in a forward-facing road image using classical image processing. The demo automatically generates a synthetic road frame if no input image exists.

## Pipeline
1. Convert to grayscale and blur.
2. Detect edges with Canny.
3. Restrict processing to a trapezoidal road-region mask.
4. Detect line segments with probabilistic Hough transform.
5. Group segments by slope and average each lane boundary.
6. Estimate normalized lateral offset and show a lane-position warning.

## Creativity / Alternative
Use Sobel gradient magnitude instead of Canny edges with `--edge sobel`. The additional lane-departure warning uses normalized image-space offset (not calibrated vehicle distance).

## Run
```powershell
python main.py
python main.py --edge sobel
python main.py --image images/my_dashcam_frame.jpg
```
Outputs are saved in `output/`.

## Demonstration
![Canny lane detection](output/lane_detection_canny.jpg)

![Sobel edge alternative](output/lane_detection_sobel.jpg)

## Observed demo result

On the generated single-frame road sample, the Canny mode reported **LANE POSITION OK**, normalized offset 0.000, and 15 Hough line segments. The Sobel alternative reported **LANE POSITION OK**, offset -0.001, and 103 segments. These offsets are image-space values, not calibrated vehicle distances.

## Limitations
This is a single-frame classical baseline. It does not track lanes over time, estimate metric road geometry, or guarantee safe driving decisions. Shadows, worn paint, curves, weather, and vehicle occlusion can cause errors.

## Learning reflection
The project combines edge detection, region-of-interest masking, line geometry, and simple image-space reasoning in an explainable lane pipeline.
