# Project 06 — ID & Luggage-Tag Rectifier

**Course:** CSE381 – Computer Vision  
**Tools:** Python, OpenCV, NumPy

## Overview
Detect a four-corner card/tag in a photograph, rectify its perspective, and improve local contrast to make printed content easier to inspect. The default sample is generated automatically and contains fictional demonstration-only text, never real personal information.

## Pipeline
1. Grayscale conversion, Gaussian blur, and Canny edges.
2. Morphological closing and contour approximation.
3. Four-corner ordering and perspective homography.
4. Perspective warp to a front-facing rectangle.
5. Local contrast enhancement using CLAHE.

## Creativity / Alternative
Compare CLAHE (`--method clahe`) with global histogram equalization (`--method histogram`). CLAHE operates on local regions and can preserve local contrast under uneven illumination.

## Run
```powershell
python main.py
python main.py --method histogram
python main.py --image images/my_tag.jpg
```
Results are saved in `output/`.

## Demonstration
![Rectified sample card](output/rectified_color.jpg)

![CLAHE contrast enhancement](output/enhanced_clahe.jpg)

## Input guidance and privacy
Use a non-sensitive sample card or luggage tag, with all four edges visible and a plain background. Do not commit real ID numbers, addresses, faces, passport details, or other personal data to a public repository. Redact information before sharing.

## Observed demo result

Both the default CLAHE mode and the histogram-equalization alternative were run on the fictional sample card and produced rectified/enhanced output images. This verifies the geometric and contrast-processing paths on the demo input; the project does not perform OCR or validate text recognition.

## Limitations
Strong glare, curved cards, cluttered backgrounds, occlusion, and low contrast can prevent reliable corner detection. CLAHE improves appearance but does not perform OCR or guarantee text recognition.

## Learning reflection
This project reuses projective geometry from the document scanner and extends it with local contrast enhancement for uneven lighting.
