import numpy as np
import torch

from models import ImageFragment
from processing.background_arrange import DARK_BACKGROUND, arrange_in_rows
from processing.fragment_orientation import orient_fragments, text_directions
from processing.fragment_straightening import straighten_fragments
from .greedy_placer import SCORE_LOG_ODDS, greedy_placement, multi_start_placement, render_groups
from .rectangle_edge_matching import dissimilarity_table, keep_text_direction
from .refinement import refine_placement

PLACEMENT_REFINED = "Multi-start + refinement"
PLACEMENT_MULTI_START = "Multi-start"
PLACEMENT_GREEDY = "Greedy"
PLACEMENTS = [PLACEMENT_REFINED, PLACEMENT_MULTI_START, PLACEMENT_GREEDY]


def run_rectangles(
    fragments: list[ImageFragment],
    model: torch.nn.Module,
    placement: str = PLACEMENT_REFINED,
    score: str = SCORE_LOG_ODDS,
    use_text_direction: bool = False,
    bg_colour: tuple[int, int, int, int] = DARK_BACKGROUND,
    device: str = "cpu",
    stop_callback=None,
) -> tuple[np.ndarray | None, list[ImageFragment]]:
    """
    Puts a document cut into rectangles back together: straightens the fragments, judges how well their sides fit each
    other with the network, places them and turns the result so its text is upright.

    Args:
        fragments (list[ImageFragment]): The extracted fragments; those that aren't rectangles are left out.
        model (torch.nn.Module): The trained network, see `load_edge_model`.
        placement (str, optional): One of PLACEMENTS.
        score (str, optional): One of SCORES, used for choosing the best layout.
        use_text_direction (bool, optional): Whether fragments whose texts (read with OCR) run in different directions
                                             can't be joined.
        bg_colour (tuple[int, int, int, int], optional): The BGRA background colour of the result.
        device (str, optional): Where the network is run.
        stop_callback (callable, optional): Function returning True if the user pressed Stop.

    Returns:
        tuple[np.ndarray | None, list[ImageFragment]]: The reconstructed image (or None after Stop)
        and the list of fragments with fallback original coordinates.

    Raises:
        ValueError: If none of the fragments is a rectangle.
    """
    def stopped():
        return stop_callback is not None and stop_callback()

    rectangles = [fragment for fragment, is_rectangle in straighten_fragments(fragments, stop_callback) if is_rectangle]
    if stopped():
        return None, []
    if not rectangles:
        raise ValueError("None of the fragments is a rectangle.")

    table = dissimilarity_table(rectangles, model, device=device, stop_callback=stop_callback)
    directions = None
    if use_text_direction and not stopped():
        directions = text_directions(rectangles, stop_callback)
        table = keep_text_direction(table, directions)
    if stopped():
        return None, []

    if placement == PLACEMENT_GREEDY:
        layout = greedy_placement(rectangles, table, stop_callback=stop_callback, directions=directions)
    else:
        layout = multi_start_placement(rectangles, table, stop_callback=stop_callback, score=score,
                                       directions=directions)
    if placement == PLACEMENT_REFINED and not stopped():
        layout = refine_placement(rectangles, table, layout, score=score, stop_callback=stop_callback,
                                  directions=directions)
    if stopped():
        return None, []

    oriented = orient_fragments(render_groups(rectangles, layout), stop_callback)
    if stopped():
        return None, []

    reconstructed_img = arrange_in_rows([group for group, _ in oriented], bg_colour)[0]

    # TODO: change that into a proper list of reconstructed fragments
    reconstructed_fragments = [
        ImageFragment(
            data=frag.data,
            original_x=frag.original_x,
            original_y=frag.original_y,
            rotation=frag.rotation,
        )
        for frag in fragments
    ]
    return reconstructed_img, reconstructed_fragments
