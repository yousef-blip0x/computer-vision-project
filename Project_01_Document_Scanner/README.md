# Project 01 — Automatic Document Scanner

**Course:** CSE381 – Computer Vision  
**University:** MSA University  
**Language:** Python  
**Main Library:** OpenCV

## 1. Project Overview

The Automatic Document Scanner is a computer vision application that transforms photographs of documents taken from different angles into flat, readable digital scans.

The system detects the document boundaries, identifies its four corners, corrects perspective distortion, and generates scanned images using image thresholding techniques.

The project also implements alternative approaches to improve flexibility and demonstrate different computer vision solutions.

## 2. Main Features

- Automatic document detection using Canny edge detection and contour approximation.
- Four-corner detection to identify document boundaries.
- Perspective correction using homography and `cv2.warpPerspective()`.
- Black-and-white document generation using adaptive thresholding.
- Noise reduction through image preprocessing when required.
- Automatic saving of processed images.

## 3. Computer Vision Pipeline

The main processing pipeline follows these stages:

1. **Image Acquisition:** Load the input document photograph.
2. **Preprocessing:** Convert the image to grayscale and apply Gaussian blur.
3. **Edge Detection:** Apply Canny edge detection.
4. **Contour Detection:** Find document boundaries and approximate contours to identify four corners.
5. **Perspective Transformation:** Calculate a perspective transformation using the detected corners and apply `warpPerspective()`.
6. **Image Enhancement:** Generate a black-and-white scan using adaptive Gaussian thresholding.

## 4. Creativity and Alternative Solutions

Two additional approaches are implemented beyond the main automatic scanning pipeline.

### A. Manual Corner Selection

When automatic corner detection fails, the user can select the four document corners manually by clicking on the image.

This provides an alternative solution for photographs with complicated backgrounds, weak edges, or difficult lighting conditions.

Run using:

```bash
python main.py --mode manual
```

**Test Result:** Manual corner selection was successfully tested, producing a perspective-corrected scan measuring 620 × 896 pixels.

### B. Alternative Thresholding Methods

Two thresholding techniques are implemented and compared:

| Method | Description |
|---|---|
| Adaptive Thresholding | Calculates local thresholds to handle uneven illumination. |
| Otsu Thresholding | Automatically calculates a global threshold based on image intensity distribution. |

Adaptive thresholding is the main scanning method, while Otsu thresholding provides an alternative for comparison.

## 5. Project Structure

```text
Project_01_Document_Scanner/
├── images/
│   └── document.jpg
├── output/
│   ├── scanned_color.jpg
│   ├── scanned_bw.jpg
│   └── scanned_otsu.jpg
├── screenshots/
│   ├── demo.png
│   ├── demo-2.png
│   ├── manual_demo.png
│   └── manual_demo_2.png
├── main.py
├── scanner_utils.py
└── README.md
```

## 6. Technologies Used

- Python
- OpenCV
- NumPy
- Canny Edge Detection
- Contour Detection
- Homography
- Perspective Transformation
- Adaptive Thresholding
- Otsu Thresholding

## 7. Installation and Execution

### Requirements

Install the dependencies from the main repository:

```bash
python -m pip install -r requirements.txt
```

### Input Image

Place a document photograph inside:

```text
images/document.jpg
```

### Run Automatic Detection

```bash
python main.py
```

### Run Manual Corner Selection

```bash
python main.py --mode manual
```

### Custom Input Image

```bash
python main.py --image images/document.jpg
```

## 8. Results

The application generates three processed images:

| Output | Description |
|---|---|
| `scanned_color.jpg` | Perspective-corrected color document. |
| `scanned_bw.jpg` | Black-and-white scan using adaptive thresholding. |
| `scanned_otsu.jpg` | Alternative black-and-white scan using Otsu thresholding. |

All results are automatically saved inside the `output` directory.

## 9. Demonstration

### Application Demonstration

![Document Scanner Demo](screenshots/demo.png)

![Document Scanner Results](screenshots/demo-2.png)

### Original Document

![Original Document](images/document.jpg)

### Perspective Corrected Document

![Scanned Color](output/scanned_color.jpg)

### Adaptive Thresholding

![Adaptive Threshold](output/scanned_bw.jpg)

### Otsu Thresholding — Alternative Method

![Otsu Threshold](output/scanned_otsu.jpg)

### Manual Corner Selection Demonstration

![Manual Selection — Screenshot 1](screenshots/manual_demo.png)

![Manual Selection — Screenshot 2](screenshots/manual_demo_2.png)

## 10. What I Learned

Through this project, I learned how classical computer vision techniques can be combined to solve a practical document-scanning problem.

I gained practical experience with edge detection, contour approximation, geometric transformations, homography, and image thresholding.

Implementing manual corner selection and comparing adaptive thresholding with Otsu thresholding also demonstrated how alternative approaches can improve the flexibility of a computer vision system.

## 11. Academic Information

**Course:** CSE381 – Computer Vision  
**University:** MSA University  
**Project:** Individual Computer Vision Portfolio  
**Author:** Yousef Mohamed
