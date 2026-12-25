"""Per-dataset coordinate-frame alignments, category taxonomies, and symmetry tables."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

# Fixed 90-degree rotations mapping UniPose9D's shared training canonical frame
# back to each dataset's label frame:
#     R_label    = R_model @ T
#     size_label = |T|^T @ size_model
OBJECT_FRAME_TURNS: Dict[str, Dict[str, Tuple[Tuple[str, float], ...]]] = {
    "nocs": {
        "mug": (("y", 90),),
    },
    "pace": {
        # PACE hammers and tape measures are trained in the Omni6D/ROPE frame
        # (quarter turn about y) and rotated back to PACE's label frame here.
        "hammer": (("y", -90),),
        "steel_tape": (("y", -90),),
        "tape_measure": (("y", -90),),
    },
    "housecat6d": {
        "remote": (("x", 180), ("z", -90)),
        "cutlery": (("x", 180), ("z", -90)),
        "box": (("y", 90),),
        "tube": (("x", 180),),
        "teapot": (("y", -90),),
        "cup": (("y", -90),),
    },
}

NOCS_CATEGORIES = ("bottle", "bowl", "camera", "can", "laptop", "mug")
HOUSECAT6D_CATEGORIES = (
    "box", "bottle", "can", "cup", "remote",
    "teapot", "cutlery", "glass", "shoe", "tube",
)

# Rigid-category canonicalization rotations used in the PACE ICCV25 workshop
# convention: R_canon = R_pace @ inv(T), so R_pace = R_canon @ T.
PACE_CANON_TO_NATIVE: Dict[str, List[List[int]]] = {
    "bottle": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "bowl": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "brush": [[0, 0, -1], [1, 0, 0], [0, -1, 0]],
    "can": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "chip_can": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "clock": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "container": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "drinkbox": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "dustpan": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "hammer": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    "handbag": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "hat": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "helmet": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "knife": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    "marker": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    "mug": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "notebook": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "pan": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "pen": [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
    "pencil": [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
    "ping_pong_ball": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "plate": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "pot": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "ramen_box": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "ramen_package": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "razor": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    "remote": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
    "sausage": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    "slipper": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "snack_box": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "snack_package": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "sneaker": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "spanner": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    "spoon": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    "squeegee": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "steel_tape": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "tape": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "tennis_ball": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "thermos": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "tissue": [[0, 0, -1], [1, 0, 0], [0, -1, 0]],
    "toothbrush": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    "toy_car": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "toys": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "trash_bin": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "wallet": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
}

PACE_CATEGORIES: Tuple[str, ...] = (
    "bottle", "bowl", "box/base_link", "box/link1", "box/link2", "box/link3",
    "brush", "can", "chip_can", "clip/link1", "clip/link2", "clock",
    "container", "cutter/base_link", "cutter/link1", "drinkbox", "dustpan",
    "hammer", "handbag", "hat", "helmet", "knife", "marker", "mug", "notebook",
    "pan", "pen", "pencil", "ping_pong_ball", "plate", "pot", "ramen_box",
    "ramen_package", "razor", "remote", "sausage", "scissor/link1",
    "scissor/link2", "slipper", "snack_box", "snack_package", "sneaker",
    "spanner", "spoon", "squeegee", "steel_tape", "tape", "tennis_ball",
    "thermos", "tissue", "toothbrush", "toy_car", "toys", "trash_bin", "wallet",
)

PACE_TEST_CATEGORIES: Tuple[str, ...] = (
    "bottle", "bowl", "box/base_link", "box/link1", "brush", "can", "chip_can",
    "clip/link1", "clip/link2", "clock", "container", "cutter/base_link",
    "cutter/link1", "drinkbox", "dustpan", "hammer", "handbag", "helmet",
    "marker", "mug", "notebook", "pan", "ping_pong_ball", "plate", "ramen_box",
    "ramen_package", "razor", "remote", "sausage", "scissor/link1",
    "scissor/link2", "slipper", "snack_box", "snack_package", "sneaker",
    "spanner", "squeegee", "steel_tape", "tape", "tennis_ball", "thermos",
    "tissue", "toothbrush", "toy_car", "toys", "trash_bin", "wallet",
)

ROPE_NAME_TO_CANON: Dict[str, str] = {
    "boxed_beverage": "carton_beverage_container",
    "bucket_noodle": "instant_noodle_cup",
    "dish": "serving_plate",
    "dustbin": "waste_bin",
    "pen": "marker",
    "picnic_basket": "basket_container",
}

ROPE_CATEGORY_SYMMETRIES: Dict[str, str] = {
    "backpack": "none",
    "ball": "x-inf/y-inf/z-inf",
    "bamboo_shoots": "y-inf",
    "banana": "x-180",
    "battery": "y-inf",
    "belt": "x-180/y-180/z-180",
    "book": "none",
    "bottle": "y-inf",
    "bowl": "y-inf",
    "box": "x-180/y-180/z-180",
    "boxed_beverage": "x-180/y-180/z-180",
    "bread": "y-180",
    "brush": "none",
    "bucket_noodle": "y-inf",
    "bumbag": "y-180",
    "cabinet": "none",
    "cake": "none",
    "calculator": "none",
    "camera": "none",
    "can": "y-inf",
    "candle": "y-inf",
    "candy": "none",
    "carrot": "y-inf",
    "chair": "none",
    "chess": "y-inf",
    "chicken_leg": "y-inf",
    "chili": "y-inf",
    "chinese_chess": "y-inf",
    "chip_can": "y-inf",
    "clock": "none",
    "coconut": "y-inf",
    "conch": "y-inf",
    "container": "y-90",
    "corn": "x-180/y-inf/z-180",
    "cucumber": "y-inf",
    "cup": "y-inf",
    "dice": "x-90/y-90/z-90",
    "dinosaur": "none",
    "dish": "y-inf",
    "doll": "none",
    "donut": "y-inf",
    "drawing": "y-90",
    "drinkbox": "y-180",
    "dumbbell": "x-180/y-180/z-inf",
    "dumpling": "y-180",
    "dustbin": "none",
    "dustpan": "none",
    "egg": "y-inf",
    "egg_tart": "y-inf",
    "eraser": "x-180/y-180/z-180",
    "facial_cream": "y-inf",
    "fan": "x-180",
    "fire_extinguisher": "none",
    "flash_light": "y-180",
    "flower_pot": "y-inf",
    "flute": "y-inf",
    "fork": "none",
    "frisbee": "y-inf",
    "garage_kit": "none",
    "garlic": "y-inf",
    "glasses": "none",
    "glasses_case": "x-180/y-180/z-180",
    "guitar": "none",
    "hair_dryer": "none",
    "hairpin": "none",
    "hamburger": "y-inf",
    "hami_melon": "x-180/y-180/z-inf",
    "hammer": "none",
    "hand_cream": "y-180",
    "handbag": "y-180",
    "hat": "none",
    "helmet": "none",
    "hot_dog": "y-180",
    "insole": "none",
    "kettle": "none",
    "keyboard": "none",
    "knife": "none",
    "laptop": "none",
    "laundry_detergent": "none",
    "lemon": "x-180/y-inf/z-180",
    "light": "y-inf",
    "lipstick": "y-inf",
    "lotus_root": "x-180/y-inf/z-180",
    "magnet": "y-inf",
    "mango": "none",
    "mangosteen": "y-inf",
    "marker": "y-inf",
    "medicine_bottle": "y-inf",
    "microwaveoven": "none",
    "mooncake": "y-inf",
    "mouse": "none",
    "mug": "none",
    "notebook": "none",
    "onion": "y-inf",
    "orange": "y-inf",
    "pad": "y-180",
    "pan": "none",
    "pancake": "x-180/y-inf/z-180",
    "pastry": "y-inf",
    "peach": "y-inf",
    "pear": "y-inf",
    "pen": "y-inf",
    "pencil": "y-inf",
    "picnic_basket": "y-180",
    "pie": "y-inf",
    "pillow": "x-180/y-180/z-180",
    "pineapple": "y-inf",
    "ping_pong_ball": "x-inf/y-inf/z-inf",
    "pitaya": "y-inf",
    "pizza": "none",
    "plate": "y-inf",
    "plug": "y-180",
    "pomegranate": "y-inf",
    "pot": "y-180",
    "power_strip": "y-180",
    "projector": "none",
    "pumpkin": "x-180/y-inf/z-180",
    "ramen_box": "y-inf",
    "ramen_package": "y-180",
    "razor": "none",
    "red_wine_glass": "y-inf",
    "remote": "none",
    "remote_control": "none",
    "ricecooker": "none",
    "rubik_cube": "x-90/y-90/z-90",
    "sausage": "x-180/y-inf/z-180",
    "scissor": "y-180",
    "shampoo": "none",
    "shoe": "none",
    "shrimp": "none",
    "slipper": "none",
    "snack_box": "y-180",
    "snack_package": "y-180",
    "sneaker": "none",
    "soap": "x-180/y-180/z-180",
    "spanner": "none",
    "speaker": "none",
    "spoon": "none",
    "squeegee": "none",
    "starfish": "y-inf",
    "steel_tape": "none",
    "stool": "y-inf",
    "suitcase": "y-180",
    "sweet_potato": "x-180/y-inf/z-180",
    "sword_bean": "x-180/y-inf/z-180",
    "table": "none",
    "table_tennis_bat": "x-180",
    "tape": "y-inf",
    "tape_measure": "none",
    "teapot": "none",
    "teddy_bear": "none",
    "tennis_ball": "x-inf/y-inf/z-inf",
    "thermos": "none",
    "timer": "none",
    "tissue": "x-180/y-180/z-180",
    "tomato": "y-inf",
    "tooth_brush": "none",
    "tooth_paste": "y-180",
    "toothbrush": "none",
    "toy_animals": "none",
    "toy_boat": "none",
    "toy_bus": "none",
    "toy_car": "none",
    "toy_motorcycle": "none",
    "toy_plane": "none",
    "toy_plant": "y-inf",
    "toy_train": "none",
    "toy_truck": "none",
    "toys": "none",
    "trash_bin": "y-inf",
    "umbrella": "none",
    "vase": "y-inf",
    "waffle": "x-180/y-90/z-180",
    "wallet": "x-180",
    "watch": "none",
    "watermelon": "x-180/y-inf/z-180",
    "whistle": "none",
}


def frame_turn(dataset: str, cat: str) -> np.ndarray:
    """Return 3x3 orthogonal rotation T mapping model frame -> dataset label frame."""
    steps = OBJECT_FRAME_TURNS.get(dataset, {}).get(cat, ())
    T = np.eye(3, dtype=np.float64)
    for k, (axis, deg) in enumerate(steps):
        M = Rotation.from_euler(axis, deg, degrees=True).as_matrix()
        T = M if k == 0 else T @ M
    return T


def frame_to_label(
    dataset: str,
    cat: str,
    R_model: np.ndarray,
    size_model: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate predicted (R, size) from UniPose9D's training frame into `dataset`'s label frame."""
    T = frame_turn(dataset, cat)
    perm = np.abs(np.rint(T))
    R_out = np.asarray(R_model, dtype=np.float64) @ T
    s_in = np.asarray(size_model)
    s_out = (perm.T @ s_in).astype(s_in.dtype)
    return R_out.astype(np.asarray(R_model).dtype), s_out


def canon_to_pace(
    R_canon: np.ndarray,
    size_canon: np.ndarray,
    cat_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert canonical-frame PACE predictions into PACE's native dataset frame."""
    convert_mat = np.asarray(
        PACE_CANON_TO_NATIVE.get(cat_name, np.eye(3)),
        dtype=np.float64,
    )
    R_pace = np.asarray(R_canon, dtype=np.float64) @ convert_mat
    half = np.asarray(size_canon, dtype=np.float64) / 2.0
    corners = np.array(
        [[sx * half[0], sy * half[1], sz * half[2]]
         for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
        dtype=np.float64,
    )
    back = (np.linalg.inv(convert_mat) @ corners.T).T
    size_pace = (back.max(axis=0) - back.min(axis=0)).astype(np.float32)
    return R_pace.astype(np.float32), size_pace
