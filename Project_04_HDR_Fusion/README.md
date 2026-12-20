# Project 04 — Multi-Exposure HDR Fusion

**Course:** CSE381 – Computer Vision  
**Tools:** Python, OpenCV, NumPy

## Overview
Combine a bracket of differently exposed images to preserve detail in bright and dark regions. A synthetic exposure bracket is generated automatically for a reproducible first run.

## Pipeline
1. Load dark, normal, and bright exposures of the same scene.
2. Check that all input frames have matching dimensions.
3. Apply OpenCV Mertens exposure fusion.
4. Produce a second result using a pixel-wise exposure-weighted average.
5. Save and compare both outputs.

## Creativity / Alternative
The alternative exposure-weighted average gives a transparent baseline against which the Mertens fusion result can be compared.

## Run
```powershell
python main.py
python main.py --images images/under.jpg images/normal.jpg images/over.jpg
```
If the default bracket is missing, `sample_data.py` generates a synthetic three-exposure set. Outputs are saved in `output/`.

## Demonstration
![Mertens exposure fusion](output/hdr_mertens.jpg)

![Exposure-weighted average alternative](output/hdr_weighted_average.jpg)

## Real capture guidance
Use three or more photos of the same static scene with different exposure settings. Keep the camera fixed; moving objects and camera motion can cause ghosting. For a phone, use exposure compensation or manual exposure while keeping focus and framing consistent.

## Observed demo result

The default synthetic three-exposure sample completed both the Mertens fusion pipeline and the pixel-wise exposure-weighted baseline, producing both saved output images. This confirms that the two implementations run end to end; no quantitative HDR-quality score or real-scene benchmark was calculated.

## Limitations
The bundled images are synthetic and demonstrate the algorithmic workflow. Real HDR quality depends on a properly captured exposure bracket, alignment, camera response, and motion handling.

## Learning reflection
This project compares a dedicated exposure-fusion operator with a simple weighted baseline and demonstrates why multiple exposures help recover detail beyond the range of one image.
