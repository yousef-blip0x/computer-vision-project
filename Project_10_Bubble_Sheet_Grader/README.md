# Project 10 — Bubble Sheet Grader

**Course:** CSE381 – Computer Vision  
**Tools:** Python, OpenCV, NumPy

## Overview
Rectify a photographed multiple-choice answer sheet, inspect bubble fill ratios, compare responses with an answer key, calculate a score, and flag ambiguous or blank responses. A synthetic marked sheet is created automatically on first run.

## Pipeline
1. Detect the sheet quadrilateral and apply a perspective warp.
2. Convert to grayscale and threshold (adaptive or Otsu).
3. Sample the interior of each known bubble location.
4. Calculate a fill ratio per option.
5. Compare selected responses with the answer key.
6. Flag multiple marks and blanks rather than silently treating them as valid answers.

## Creativity / Alternative
- Switch between adaptive and Otsu thresholding with `--threshold`.
- Multiple selected bubbles are flagged as AMBIGUOUS for manual review.
- Per-question fill ratios are printed for debugging.

## Run
```powershell
python main.py
python main.py --threshold otsu
python main.py --image images/my_answer_sheet.jpg
```
Outputs are saved in `output/`.

## Demonstration
![Graded bubble sheet](output/graded_sheet.jpg)

![OMR binary threshold](output/omr_binary.png)

## Template requirement
The coordinates in this educational prototype match the included generated template. For a real printed sheet, preserve the template layout or update the bubble-center coordinates and answer key to match your own design. The included sample intentionally contains a multiple-mark and a blank response to exercise exception handling.

## Observed demo result

The generated answer sheet scored **3/5**: Questions 1–3 matched the answer key, Question 4 was flagged as ambiguous because multiple choices were marked, and Question 5 was flagged as blank. This demonstrates the scoring and exception-handling paths on the included template, not validated exam-grading accuracy.

## Limitations
Reliable OMR needs consistent printing, page alignment, calibrated bubble coordinates, and carefully chosen fill thresholds. This prototype is a single-sheet demonstration, not a validated high-volume exam system.

## Learning reflection
This project demonstrates how geometric correction, local binary measurements, decision thresholds, and explicit ambiguity handling can form an interpretable optical-mark-recognition pipeline.
