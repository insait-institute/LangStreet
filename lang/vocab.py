# SPDX-License-Identifier: MIT
"""Text vocabularies and dataset class mappings.

KITTI-360 and Virtual KITTI 2 are scored on the Cityscapes classes; Waymo on its
camera-segmentation classes. ``PROPOSAL_VOCAB`` drives the SAM 3 concept
prompts, so the field also carries long-tail street concepts for open queries.
"""

PROMPT_TEMPLATE = "This is a photo of a {}."

# Cityscapes / KITTI-360 evaluation classes (index = trainId) -> text query.
CITYSCAPES19 = {
    "road": "road", "sidewalk": "sidewalk", "building": "building", "wall": "wall",
    "fence": "fence", "pole": "pole", "traffic light": "traffic light",
    "traffic sign": "traffic sign", "vegetation": "vegetation", "terrain": "terrain",
    "sky": "sky", "person": "person", "rider": "rider", "car": "car", "truck": "truck",
    "bus": "bus", "train": "train", "motorcycle": "motorcycle", "bicycle": "bicycle",
}
CLASS_NAMES = list(CITYSCAPES19.keys())
CLASS_QUERIES = [CITYSCAPES19[c] for c in CLASS_NAMES]
SKY_TRAIN_ID = CLASS_NAMES.index("sky")

LONG_TAIL = [
    "zebra crossing", "road marking", "manhole cover", "curb", "billboard",
    "advertisement", "street lamp", "trash bin", "bench", "fire hydrant", "guard rail",
    "bridge", "van", "window", "door", "stairs", "hedge", "parked bicycle",
]
PROPOSAL_VOCAB = CLASS_NAMES + LONG_TAIL

# ---------------------------------------------------------------- KITTI-360
# kitti360scripts labelId -> trainId, including the evaluation-time merges of
# the official script (garage -> building, gate -> fence, smallpole -> pole).
KITTI360_LABELID2TRAIN = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8,
                          22: 9, 23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16,
                          32: 17, 33: 18, 34: 2, 35: 4, 37: 5}
# The official evalPixelLevelSemanticLabeling.py does not score 'bus' and 'train'.
OFFICIAL_EXCLUDED = {15, 16}
# Cityscapes categories (secondary metric).
CLASS2CAT = {0: 0, 1: 0, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 2, 8: 3, 9: 3,
             10: 4, 11: 5, 12: 5, 13: 6, 14: 6, 15: 6, 16: 6, 17: 6, 18: 6}
CAT_NAMES = ["flat", "construction", "object", "nature", "sky", "human", "vehicle"]

# -------------------------------------------------------------------- Waymo
# Camera-segmentation classes (v1.4.x). GT PNGs store the raw semantic id.
WAYMO_CLASSES = {
    0: "UNDEFINED", 1: "EGO_VEHICLE", 2: "CAR", 3: "TRUCK", 4: "BUS",
    5: "OTHER_LARGE_VEHICLE", 6: "BICYCLE", 7: "MOTORCYCLE", 8: "TRAILER",
    9: "PEDESTRIAN", 10: "CYCLIST", 11: "MOTORCYCLIST", 12: "BIRD",
    13: "GROUND_ANIMAL", 14: "CONSTRUCTION_CONE_POLE", 15: "POLE",
    16: "PEDESTRIAN_OBJECT", 17: "SIGN", 18: "TRAFFIC_LIGHT", 19: "BUILDING",
    20: "ROAD", 21: "LANE_MARKER", 22: "ROAD_MARKER", 23: "SIDEWALK",
    24: "VEGETATION", 25: "SKY", 26: "GROUND", 27: "DYNAMIC", 28: "STATIC",
}
# Official protocol: every class except UNDEFINED keeps its own evaluation slot.
WAYMO_OFFICIAL_QUERY = {
    1: "ego vehicle hood", 2: "car", 3: "truck", 4: "bus", 5: "large vehicle",
    6: "bicycle", 7: "motorcycle", 8: "trailer", 9: "person", 10: "cyclist",
    11: "motorcyclist", 12: "bird", 13: "animal", 14: "traffic cone", 15: "pole",
    16: "object carried by a pedestrian", 17: "sign", 18: "traffic light",
    19: "building", 20: "road", 21: "lane marker", 22: "road marking",
    23: "sidewalk", 24: "vegetation", 25: "sky", 26: "ground",
    27: "dynamic object", 28: "static object",
}
WAYMO_OFFICIAL_IDS = sorted(WAYMO_OFFICIAL_QUERY)
WAYMO_OFFICIAL_NAMES = [WAYMO_CLASSES[i] for i in WAYMO_OFFICIAL_IDS]
# 17-class subset with a crisp open-vocabulary phrasing (None = ignored).
WAYMO_SUBSET_QUERY = {
    0: None, 1: None, 2: "car", 3: "truck", 4: "bus", 5: None, 6: "bicycle",
    7: "motorcycle", 8: None, 9: "person", 10: "rider", 11: "rider", 12: None,
    13: None, 14: None, 15: "pole", 16: None, 17: "traffic sign", 18: "traffic light",
    19: "building", 20: "road", 21: "road marking", 22: "road marking",
    23: "sidewalk", 24: "vegetation", 25: "sky", 26: "terrain", 27: None, 28: None,
}
WAYMO_SUBSET_QUERIES = sorted({q for q in WAYMO_SUBSET_QUERY.values() if q},
                              key=lambda q: list(WAYMO_SUBSET_QUERY.values()).index(q))

# Default text bank: evaluation classes of all three datasets + long-tail concepts.
DEFAULT_QUERIES = list(dict.fromkeys(
    CLASS_QUERIES + LONG_TAIL + [WAYMO_OFFICIAL_QUERY[i] for i in WAYMO_OFFICIAL_IDS]))
