from models import ImageFragment, EdgePixelAttributionOption, RotationOption
import numpy as np
import cv2
import random
from src.processing import background_arrange, fragment_rotation

class ProcessingStopped(Exception):
    """Raised in the worker thread when the user pressed Stop and there's no partial result worth keeping."""


def raise_if_stopped(stop_callback):
    """Raises ProcessingStopped if the user pressed Stop (stop_callback returns True)."""
    if stop_callback is not None and stop_callback():
        raise ProcessingStopped

def split_image(
    original_image: np.ndarray,
    mask: np.ndarray,
    edge_pixel_option: str
) -> list[ImageFragment]:

    """
    Splits an image into individual fragments based on a provided split mask and resolves 
    border pixels according to a specified attribution strategy.

    Border pixels are either dropped entirely, assigned to one of the pieces they neighbour 
    randomly, or deterministically assigned to one of the pieces they neighbour so that all 
    pixels laying on a given edge get attributed to the same piece. 

    Each fragmented image is extracted into a cropped bounding box with a 10-pixel transparent 
    padding and an appended alpha channel.

    Args:
        original_image (np.ndarray): The source image array from which to extract pixel data.
        mask (np.ndarray):  A binary mask where 0 represents the interior of the fragments and 
                            1 represents the borders between fragments.
        edge_pixel_option (str):    The strategy for handling border pixels. Must match a valid 
                                    `EdgePixelAttributionOption` value.

    Returns:
        list[ImageFragment]:    A list of extracted image fragments. Each fragment contains padded 
                                image data with an alpha channel, along with its original x and y 
                                coordinates.

    Raises:
        ValueError: If an unknown `edge_pixel_option` is provided.
    """
    
    # invert the mask: fragments become 1 (foreground), borders become 0 (background) in order to be supported by cv2.connectedComponentsWithStats
    pieces_mask = (mask == 0).astype(np.uint8)

    # identify distinct pieces and fetch their bounding boxes
    # connectivity=4 so that diagonal pixels aren't grouped if separated by a border
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        pieces_mask,
        connectivity=4
    )

    # filter out noise (e.g. isolated pixels misclassified as pieces)
    valid_piece_ids = []
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 10:
            labels[labels == i] = 0
        else:
            valid_piece_ids.append(i)

    # save original labels to prevent border attribution from influencing subsequent neighbor detection
    original_piece_labels = labels.copy()

    # identify border pixels
    border_ys, border_xs = np.where(mask != 0)

    # apply the selected attribution strategy
    if edge_pixel_option == EdgePixelAttributionOption.DISAPPEAR.value:
        pass

    elif edge_pixel_option in (
        EdgePixelAttributionOption.RANDOM_ATTRIBUTION.value,
        EdgePixelAttributionOption.NON_RANDOM_ATTRIBUTION.value
    ):

        for y, x in zip(border_ys, border_xs):

            neighboring_labels = get_neighboring_piece_labels(
                y, x, original_piece_labels
            )

            # if edge pixel is only surrounded by edge pixels, get a label from these other edge pixels
            if not neighboring_labels:
                neighboring_labels = get_neighboring_piece_labels(
                    y, x, labels
                )

            if not neighboring_labels: 
                continue

            if edge_pixel_option == EdgePixelAttributionOption.RANDOM_ATTRIBUTION.value:
                selected_label = random.choice(list(neighboring_labels))

            else:
                selected_label = min(neighboring_labels)

            labels[y, x] = selected_label

    else:
        raise ValueError(
            f"Unknown edge pixel attribution option: {edge_pixel_option}"
        )

    # extract fragments
    fragments = []
    padding = 10
    channels = original_image.shape[2]

    for i in valid_piece_ids:

        ys, xs = np.where(labels == i)

        if len(ys) == 0:
            continue

        # Calculate bounding box
        x, y = xs.min(), ys.min()
        w = xs.max() - x + 1
        h = ys.max() - y + 1

        # extract the exact mask and image crop for this specific piece
        piece_label_mask = (labels[y:y+h, x:x+w] == i)
        piece_crop = original_image[y:y+h, x:x+w]

        pad_h, pad_w = h + 2 * padding, w + 2 * padding

        # initialize a zeroed (transparent) array with an alpha channel
        fragment_data = np.zeros(
            (pad_h, pad_w, channels),
            dtype=np.uint8
        )

        # view into the center of the padded array where the piece will go
        target_region = fragment_data[
            padding:padding+h,
            padding:padding+w
        ]

        # map original pixels to the target region using the boolean mask
        for ch in range(channels-1):
            target_region[piece_label_mask, ch] = (
                piece_crop[:, :, ch][piece_label_mask]
            )

        # set alpha channel to fully opaque for the piece pixels
        target_region[piece_label_mask, channels-1] = 255

        fragments.append(ImageFragment(
            data=fragment_data,
            original_x=x,
            original_y=y
        ))

    return fragments

def get_neighboring_piece_labels(
    y: int,
    x: int,
    labels: np.ndarray
) -> set[int]:
    """
    Identifies the unique IDs of all fragments adjacent to a given pixel.

    This function checks the 4-way neighborhood (top, bottom, left, right) of the 
    given coordinates within the label matrix. It ignores out-of-bounds coordinates 
    and background pixels (label 0).

    Args:
        y (int): The y-coordinate of the target pixel.
        x (int): The x-coordinate of the target pixel.
        labels (np.ndarray): A 2D array of integers where each value corresponds 
            to a distinct piece label (or 0 for background/unassigned).

    Returns:
        set[int]: A set containing the integer labels of all valid neighboring pieces.
    """

    h, w = labels.shape
    neighboring_labels = set()

    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ny, nx = y + dy, x + dx

        if 0 <= ny < h and 0 <= nx < w:
            neighbor_label = labels[ny, nx]

            if neighbor_label != 0:
                neighboring_labels.add(neighbor_label)

    return neighboring_labels

def fragment_image(image: np.ndarray, mask: np.ndarray, edge_pixel_option: str,
                       rotation_option: str, stop_callback=None) -> tuple[list[ImageFragment], np.ndarray]:
        """
        Executes the full fragmentation pipeline on a single image: cuts the image into pieces, rotates them (if such option is selected) and scatters them on a background.

        It doesn't read anything from the UI and doesn't change ProjectSession, so it can run in the worker thread.

        Args:
            image (np.ndarray): The original source image matrix.
            mask (np.ndarray): The binary cut mask.
            edge_pixel_option (str): The selected EdgePixelAttributionOption value.
            rotation_option (str): The selected RotationOption value.
            stop_callback (callable, optional): Function returning True if the user pressed Stop - checked between the steps.

        Returns:
            tuple[list[ImageFragment], np.ndarray]: The fragments and the finalized, composited image of the scattered fragments.

        Raises:
            ProcessingStopped: If the user pressed Stop.
        """

        height, width = image.shape[:2]

        # cut the image into pieces along the mask lines
        fragments_list = split_image(image, mask, edge_pixel_option)
        raise_if_stopped(stop_callback)

        # rotate pieces according to the selected dropdown option
        if rotation_option == RotationOption.ROTATION_RANDOM.value:
            fragments_list = fragment_rotation.rotate_fragments_randomly(fragments_list)
        elif rotation_option == RotationOption.ROTATION_90DEG.value:
            fragments_list = fragment_rotation.rotate_fragments_90deg(fragments_list)
        elif rotation_option == RotationOption.ROTATION_180DEG.value:
            fragments_list = fragment_rotation.rotate_fragments_180deg(fragments_list)
        raise_if_stopped(stop_callback)

        # scatter the pieces on a background that contrasts with the document
        bg_colour = background_arrange.pick_background_colour(image)
        pieces_on_background = background_arrange.arrange_on_background(height, width, fragments_list, bg_colour)

        return fragments_list, pieces_on_background