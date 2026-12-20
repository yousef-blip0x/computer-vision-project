
import cv2
import argparse
from pathlib import Path

from scanner_utils import (
    detect_document,
    four_point_transform,
    manual_corner_selection,
    create_scan
)


def main():

    # Command-line options
    parser = argparse.ArgumentParser(
        description="Computer Vision Document Scanner"
    )

    parser.add_argument(
        "--image",
        default="images/document.jpg",
        help="Input document image"
    )

    parser.add_argument(
        "--mode",
        choices=["auto", "manual"],
        default="auto",
        help="Automatic or manual corner selection"
    )

    args = parser.parse_args()

    # Load image
    image_path = Path(args.image)

    if not image_path.exists():
        print("ERROR: Image not found:", image_path)
        return

    image = cv2.imread(str(image_path))

    if image is None:
        print("ERROR: Could not read image.")
        return

    print("================================")
    print("     DOCUMENT SCANNER")
    print("================================")

    print("Original image loaded successfully!")

    # Detect document corners
    if args.mode == "auto":

        corners = detect_document(image)

        if corners is None:
            print("Automatic detection failed.")
            print("Try using manual mode.")
            return

        print("Document detected automatically!")

    else:

        corners = manual_corner_selection(image)

        if corners is None:
            print("Manual selection cancelled.")
            return

        print("Manual corners selected!")

    # Perspective correction
    scanned_color = four_point_transform(image, corners)

    # Main scanning method
    scanned_bw = create_scan(
        scanned_color,
        method="adaptive"
    )

    # Creative alternative: Otsu thresholding
    scanned_otsu = create_scan(
        scanned_color,
        method="otsu"
    )

    # Save results
    output = Path("output")
    output.mkdir(exist_ok=True)

    cv2.imwrite(
        str(output / "scanned_color.jpg"),
        scanned_color
    )

    cv2.imwrite(
        str(output / "scanned_bw.jpg"),
        scanned_bw
    )

    cv2.imwrite(
        str(output / "scanned_otsu.jpg"),
        scanned_otsu
    )

    print("\nScanning completed successfully!")
    print("Output folder:", output.resolve())
    print(
        "Scanned dimensions:",
        scanned_color.shape[1],
        "x",
        scanned_color.shape[0]
    )

    print("\nGenerated files:")
    print("- scanned_color.jpg")
    print("- scanned_bw.jpg")
    print("- scanned_otsu.jpg")

    # Display results
    cv2.imshow("Original Document", image)
    cv2.imshow("Scanned Color", scanned_color)
    cv2.imshow("Adaptive Threshold", scanned_bw)
    cv2.imshow("Otsu Threshold - Alternative", scanned_otsu)

    print("\nPress any key on an image window to exit.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
