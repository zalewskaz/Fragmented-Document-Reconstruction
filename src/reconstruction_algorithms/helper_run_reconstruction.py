from pathlib import Path
import cv2
import sys

# fix imports
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from utils import read_image
from processing import get_fragment_contours, extract_fragments
from models import ExtractionMethod
from reconstruction_algorithms import run_pairwise

if __name__ == "__main__":
    # path = root_dir.parent / "data/unrotated_strips/0000009966_20261117_115656.png"
    # path = root_dir.parent / "data/unrotated_strips/0000018957_20261117_115708.png"
    # path = root_dir.parent / "data/unrotated_strips/0000093958_20261117_115721.png"
    path = root_dir.parent / "data/unrotated_strips/0000121291_20261117_115743.png"
    # path = root_dir.parent / "data/unrotated_strips/0000136298_20261117_115800.png"
    # path = root_dir.parent / "data/unrotated_strips/0000137530_20261117_115812.png"
    # path = root_dir.parent / "data/unrotated_strips/aee44c00_20261117_115827.png"
    # path = root_dir.parent / "data/unrotated_strips/avc85f00-page02_3_20261117_115841.png"

    # read in specified file
    image_matrix = read_image(path)

    # extract fragments through the extracting function into a list
    extraction_mask, contour_mask = get_fragment_contours(image_matrix, ExtractionMethod.FLOOD_FILL)
    extracted_fragments = extract_fragments(image_matrix, extraction_mask)

    algorithm_configs = [
        ("ortools", False, "left"),
        ("ortools", True, "left"),
        ("greedy recursive", False, "left"),
        ("append to anchor", False, "left"),
        ("append to anchor", False, "right"),
        ("append to anchor", False, "both"),
    ]

    scoring_configs = [
        ("compare edge pixels", 0.5),
        ("compare edge pixels", 0.0),  # exact match
        ("linear gradient extrapolation", 0.5),
        ("mahalanobis gradient compatibility", 0.5),
    ]

    result_images = []
    for matching_algorithm, use_anchor, anchor in algorithm_configs:
        for scoring_function, blur_fraction in scoring_configs:
            for norm in ["L1", "L2"]:
                result = run_pairwise(
                    extracted_fragments,
                    matching_algorithm=matching_algorithm,
                    scoring_function=scoring_function,
                    use_anchor=use_anchor,
                    anchor=anchor,
                    blur_fraction=blur_fraction,
                    scoring_norm=norm,
                )
                if result is None:
                    continue
                result_image, _ = result
                label = (
                    f"Algo: {matching_algorithm} (anchor={anchor}, use_anchor={use_anchor}) | "
                    f"Score: {scoring_function} (blur={blur_fraction}) | Norm: {norm}"
                )
                result_images.append((label, result_image))

    # test various blur weights
    # blur_weight_options = [k * 0.1 for k in range(0, 11)]
    # for blur_weight in blur_weight_options:
    #     result_image, _ = run_pairwise(
    #         extracted_fragments,
    #         matching_algorithm="greedy recursive",
    #         scoring_function="compare edge pixels",
    #         blur_fraction=blur_weight,
    #     )
    #     label = f"Blur weight: {blur_weight:.1f}"
    #     result_images.append((label, result_image))

    # display result images
    cv2.namedWindow("Test Viewer", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Test Viewer", 800, 1000)

    for label, image in result_images:
        cv2.setWindowTitle("Test Viewer", label)
        cv2.imshow("Test Viewer", image)
        cv2.waitKey(0)  # wait indefinitely for a keystroke

    cv2.destroyAllWindows()  # close the window once a key is pressed