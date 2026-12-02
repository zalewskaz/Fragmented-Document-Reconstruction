import numpy as np
import torch

from models import ImageFragment
from processing.background_arrange import DARK_BACKGROUND, arrange_in_rows
from processing.fragment_orientation import orient_fragments, text_directions
from processing.fragment_straightening import straighten_fragments
from .greedy_placer import (
    PlacedFragment, SCORE_LOG_ODDS, greedy_placement, group_members, multi_start_placement, render_groups,
)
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
        tuple[np.ndarray | None, list[ImageFragment]]: The result, where parts that couldn't be joined are shown next
        to each other, and where each fragment is in it (see `fragment_poses`); None and an empty list after Stop.

    Raises:
        ValueError: If none of the fragments is a rectangle.
    """
    def stopped():
        return stop_callback is not None and stop_callback()

    straightened = straighten_fragments(fragments, stop_callback)
    kept = [i for i, (_, is_rectangle) in enumerate(straightened) if is_rectangle]
    rectangles = [straightened[i][0] for i in kept]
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

    groups = [group for group, _ in oriented]
    image, positions = arrange_in_rows(groups, bg_colour)
    return image, fragment_poses([fragments[i] for i in kept], rectangles, layout, groups, positions)


def fragment_poses(
    fragments: list[ImageFragment],
    rectangles: list[ImageFragment],
    layout: list[PlacedFragment | None],
    groups: list[ImageFragment],
    positions: list[tuple[int, int, int, int]],
) -> list[ImageFragment]:
    """
    Where each fragment ended up in the result, in the same form as the fragments made by cutting a document: the data
    of the fragment as it was given, the top left corner of the upright fragment in the result and how many degrees
    (counter-clockwise) the given fragment is rotated compared to the result.

    Args:
        fragments (list[ImageFragment]): The given fragments that are rectangles.
        rectangles (list[ImageFragment]): The same fragments straightened.
        layout (list[PlacedFragment | None]): Where they were placed.
        groups (list[ImageFragment]): The drawn groups (see `render_groups`) turned upright.
        positions (list[tuple[int, int, int, int]]): Where the groups are in the result (see `arrange_in_rows`).

    Returns:
        list[ImageFragment]: One for every placed fragment, in the order of `fragments`.
    """
    poses = {}
    for members, group, (group_x, group_y, _, _) in zip(group_members(layout), groups, positions):
        left = min(layout[a].x for a in members)
        top = min(layout[a].y for a in members)
        width = max(layout[a].x + layout[a].width for a in members) - left
        height = max(layout[a].y + layout[a].height for a in members) - top
        # the drawn groups start with no rotation, so this is how many quarter turns the orientation added
        group_turns = round(group.rotation / 90) % 4
        for a in members:
            place = layout[a]
            x, y = turned_corner(place.x - left, place.y - top, place.width, place.height, width, height, group_turns)
            turned = rectangles[a].rotation - fragments[a].rotation + 90 * (place.turns + group_turns)
            poses[a] = ImageFragment(data=fragments[a].data, original_x=group_x + x, original_y=group_y + y,
                                     rotation=-turned % 360)
    return [poses[a] for a in sorted(poses)]


def turned_corner(x: int, y: int, width: int, height: int, image_width: int, image_height: int,
                  turns: int) -> tuple[int, int]:
    """The top left corner of a box after its image is turned by `turns` quarter turns counter-clockwise (np.rot90)."""
    for _ in range(turns):
        x, y, width, height = y, image_width - x - width, height, width
        image_width, image_height = image_height, image_width
    return x, y
