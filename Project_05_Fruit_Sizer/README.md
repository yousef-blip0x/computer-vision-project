# Project 05 — Photogrammetric Fruit Sizer

**Course:** CSE381 – Computer Vision  
**Tools:** Python, OpenCV, NumPy

## Overview
Segment fruit-like objects, measure their image dimensions, and convert pixels to centimetres using a known scale. The default synthetic image contains a labelled 10 cm reference bar and is generated automatically on first run.

## Pipeline
1. Convert the image to HSV.
2. Segment red, yellow/orange, and green hue ranges.
3. Clean the binary mask with morphological opening/closing.
4. Extract fruit contours and fit rotated minimum-area rectangles.
5. Convert pixel dimensions to centimetres using `--pixels-per-cm`.

## Creativity / Alternative
Use `--method otsu` for a grayscale global-threshold segmentation baseline instead of HSV colour segmentation. A simple hue category is also reported as a colour cue; it is not a botanical ripeness diagnosis.

## Run
```powershell
python main.py
python main.py --method otsu
python main.py --image images/my_fruit.jpg --pixels-per-cm 18.6
```
Outputs are written to `output/`.

## Demonstration
![HSV fruit measurement](output/fruit_sizing_hsv.jpg)

![Fruit segmentation mask](output/fruit_mask_hsv.png)

## Calibration
For a real photograph, put a ruler or reference card on the same plane as the fruit. Measure a known segment in pixels and divide by its real length in centimetres to obtain pixels/cm. The default 20 pixels/cm value belongs only to the generated sample.

## Observed demo result

On the bundled generated sample, HSV segmentation detected five fruit-like objects using the sample's 20 pixels/cm scale. The Otsu alternative detected four foreground objects. The count difference shows that the segmentation methods produce different masks on this sample; it is not a real-world accuracy measurement.

## Limitations
Perspective, shadows, overlapping fruit, background colours similar to the fruit, and inaccurate calibration affect measurements. The generated example is synthetic, not a measured food-quality dataset.

## Learning reflection
This project demonstrates that segmentation alone does not produce real-world dimensions: a geometric scale reference is essential.
