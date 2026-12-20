# Project 07 — Build-Your-Own ISP Demo

**Course:** CSE381 – Computer Vision  
**Tools:** Python, OpenCV, NumPy, Streamlit

## Overview
Demonstrate a compact image-signal-processing pipeline that converts a single-channel Bayer mosaic into a colour image. The pipeline performs black-level correction, demosaicing, white balance, and gamma encoding. A simulated RGGB sample is generated automatically.

## Pipeline
1. Subtract a small black-level offset.
2. Reconstruct colour channels from the Bayer mosaic (demosaicing).
3. Apply per-channel white-balance gains.
4. Apply gamma encoding to produce a displayable image.

## Creativity / Alternative
Compare bilinear demosaicing with OpenCV's edge-aware Bayer demosaicing. The Streamlit interface also exposes gamma as an interactive control.

## Run
Command-line demonstration:
```powershell
python main.py
python main.py --demosaic edge --gamma 2.0
```
Interactive app:
```powershell
streamlit run app.py
```
Outputs are saved in `output/`.

## Demonstration
![Simulated Bayer mosaic](output/bayer_mosaic.png)

![Processed ISP output](output/isp_processed.png)

## Input note
The bundled sample is a simulated RGGB mosaic, not a camera manufacturer's RAW file. A real sensor file requires knowledge of its Bayer pattern, bit depth, black level, and camera-specific metadata.

## Observed demo result

The default bilinear demosaicing path and the edge-aware alternative (tested with gamma 2.0) both completed on the generated RGGB sample and saved processed images. This is an end-to-end pipeline check, not a calibrated colour-accuracy benchmark.

## Limitations
This educational ISP uses simplified fixed white-balance gains and gamma. It is not a full camera pipeline and should not be presented as calibrated colour science.

## Learning reflection
The project illustrates that a sensor mosaic is not yet a normal RGB photograph: demosaicing, colour correction, and tone encoding are necessary stages.
