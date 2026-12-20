
import cv2
import numpy as np


def order_points(points):
    points = np.array(points, dtype="float32")
    result = np.zeros((4, 2), dtype="float32")

    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).flatten()

    result[0] = points[np.argmin(sums)]
    result[2] = points[np.argmax(sums)]
    result[1] = points[np.argmin(differences)]
    result[3] = points[np.argmax(differences)]

    return result


def four_point_transform(image, points):
    rect = order_points(points)
    tl, tr, br, bl = rect

    width = int(max(
        np.linalg.norm(br - bl),
        np.linalg.norm(tr - tl)
    ))

    height = int(max(
        np.linalg.norm(tr - br),
        np.linalg.norm(tl - bl)
    ))

    width = max(width, 1)
    height = max(height, 1)

    destination = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype="float32")

    matrix = cv2.getPerspectiveTransform(rect, destination)

    return cv2.warpPerspective(
        image, matrix, (width, height)
    )


def detect_document(image):
    height, width = image.shape[:2]

    scale = min(1000 / max(height, width), 1.0)

    resized = cv2.resize(
        image, None, fx=scale, fy=scale
    )

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(
        contours, key=cv2.contourArea, reverse=True
    )

    for contour in contours[:15]:
        perimeter = cv2.arcLength(contour, True)

        approx = cv2.approxPolyDP(
            contour, 0.02 * perimeter, True
        )

        if (
            len(approx) == 4
            and cv2.contourArea(contour) > 0.05 * resized.shape[0] * resized.shape[1]
        ):
            return approx.reshape(4, 2).astype("float32") / scale

    return None


def manual_corner_selection(image):
    height, width = image.shape[:2]
    scale = min(1000 / max(height, width), 1.0)

    display = cv2.resize(image, None, fx=scale, fy=scale)
    points = []

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            cv2.circle(display, (x, y), 6, (0, 0, 255), -1)
            cv2.imshow("Manual Selection", display)

    cv2.namedWindow("Manual Selection")
    cv2.setMouseCallback("Manual Selection", click)

    print("Click the four corners of your document.")

    while len(points) < 4:
        if cv2.waitKey(20) & 0xFF == 27:
            cv2.destroyWindow("Manual Selection")
            return None

    cv2.destroyWindow("Manual Selection")

    return np.array(points, dtype="float32") / scale




def create_scan(image, method="adaptive"):
    """
    Document scanning with two thresholding methods.

    adaptive: Original adaptive threshold method.
    otsu: Alternative global thresholding method.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if method == "adaptive":

        # Restore the original working approach
        result = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            10
        )

    elif method == "otsu":

        # Alternative thresholding approach
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        _, result = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    else:
        raise ValueError("Unknown scanning method.")

    return result
