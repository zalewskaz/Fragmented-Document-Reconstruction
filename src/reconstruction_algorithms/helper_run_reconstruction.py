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
from reconstruction_algorithms import reconstruct_unrotated_strips

if __name__=="__main__":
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

    result_images = []
    for approach in ["ortools", "ortools_anchor", "greedy_recursive", "append_left", "append_right", "append_both"]:
        for score in ["blur", "exact_match", "linear_gradient", "mgc"]:
            for norm in ["L1", "L2"]:
                result_image, _ = reconstruct_unrotated_strips(extracted_fragments, approach, score, norm=norm)
                label = f"Approach: {approach} | Score: {score} | Norm: {norm}"
                result_images.append((label, result_image))

    # test various blur weights
    # blur_weight_options = [k*0.1 for k in range(0,11)]
    # for blur_weight in blur_weight_options:
    #     result_image = reconstruct_unrotated_strips(extracted_fragments, "greedy_recursive", "blur", blur_weight=blur_weight)
    #     label = f"Blur weight: {blur_weight}"
    #     result_images.append((label, result_image))
    # eye-test results: weird, depends a lot on the image -- some work better with large blur, some with small, some same for all
    # some have a weird function with max somewhere on the blur spectrum
    
    # display result images
    cv2.namedWindow("Test Viewer", cv2.WINDOW_NORMAL)    
    cv2.resizeWindow("Test Viewer", 800, 1000)

    for label, image in result_images:
        cv2.setWindowTitle("Test Viewer", label)
        cv2.imshow("Test Viewer", image)
        cv2.waitKey(0) # wait indefinitely for a keystroke
    
    cv2.destroyAllWindows() # close the window once a key is pressed
