# CSE381 Computer Vision Portfolio

A solo portfolio of ten classical computer-vision projects implemented in Python and OpenCV.

**Course:** CSE381 – Computer Vision  
**University:** MSA University

## Projects

| # | Project | Core techniques |
|---|---|---|
| 01 | [Automatic Document Scanner](Project_01_Document_Scanner/README.md) | Canny, contours, homography, adaptive threshold |
| 02 | [Egyptian Coin Counter & Sorter](Project_02_Coin_Counter/README.md) | Hough circles, radius classes, contour alternative |
| 03 | [Panorama Stitcher](Project_03_Panorama_Stitcher/README.md) | SIFT/ORB, ratio test, RANSAC homography, blending |
| 04 | [HDR Fusion](Project_04_HDR_Fusion/README.md) | Multi-exposure fusion, weighted-average baseline |
| 05 | [Fruit Sizer](Project_05_Fruit_Sizer/README.md) | HSV segmentation, contours, reference-scale measurement |
| 06 | [ID & Tag Rectifier](Project_06_ID_Rectifier/README.md) | Canny, contour geometry, homography, CLAHE |
| 07 | [Mini ISP Demo](Project_07_ISP_Demo/README.md) | Bayer mosaic, demosaicing, white balance, gamma |
| 08 | [Lane Detection](Project_08_Lane_Detection/README.md) | Canny/Sobel, ROI, HoughLinesP, lane warning |
| 09 | [Sports Court Tactical View](Project_09_Sports_Court/README.md) | HSV segmentation, court homography, Hough lines |
| 10 | [Bubble Sheet Grader](Project_10_Bubble_Sheet_Grader/README.md) | Perspective correction, thresholding, fill ratios, OMR |

## Setup

Use Python 3.12 or newer with compatible wheels for your platform. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Each project is self-contained. Change into its folder and run `python main.py`. If the expected sample input is missing, the project creates a deterministic synthetic test image in its `images/` directory.

Project 07 also includes an optional Streamlit interface:

```powershell
cd Project_07_ISP_Demo
streamlit run app.py
```

## Run all demos on Windows

After syncing this repository and installing the requirements, run this from the repository root:

```powershell
.\\run_all_demos.ps1
```

This executes Projects 02–10 without opening image windows. Missing sample inputs are generated automatically, and outputs are saved in each project's `output/` folder. The script prints a pass/fail summary.

## Synthetic sample data

Synthetic sample generators are included so every project can be run without collecting photographs first. Generated inputs are clearly labelled and are intended for algorithm demonstrations and repeatable testing. They are **not** substitutes for real-world validation, verified currency measurements, calibrated camera data, or genuine photographs. Each README describes what is needed to replace the sample with real data.

## Creativity and alternatives

Each project includes at least one comparison, alternative algorithm, calibration feature, or additional decision-support function beyond its basic pipeline.

## Repository conventions

- Each project contains its own `main.py`, sample generator, and README.
- Generated results are written to each project's `output/` directory.
- Do not commit personal IDs, private photos, credentials, or sensitive data.
