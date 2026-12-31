"""Fixed labels and values that match the revised Analysis methods."""

CLASS_TO_ID = {
    "background": 0,
    "marginal_damage": 1,
    "lamina_damage": 2,
    "necrotic_damage": 3,
    "frass_or_dirt": 4,
    "undamaged_leaf": 5,
}
ID_TO_CLASS = {value: key for key, value in CLASS_TO_ID.items()}
CLASS_IDS = (0, 1, 2, 3, 4, 5)
MARGINAL_ID = 1
LAMINA_ID = 2
NECROSIS_ID = 3
FRASS_ID = 4
UNDAMAGED_ID = 5
DAMAGE_ID = MARGINAL_ID
IGNORE_ID = 255
HERBIVORY_LOSS_IDS = (MARGINAL_ID, LAMINA_ID)
LESION_IDS = (MARGINAL_ID, LAMINA_ID, NECROSIS_ID, FRASS_ID)

# Denominator is every non-background leaf pixel. Herbivory loss is marginal
# plus lamina tissue loss. Necrosis and frass/dirt stay out of that numerator.
LEAF_CLASS_IDS = (MARGINAL_ID, LAMINA_ID, NECROSIS_ID, FRASS_ID, UNDAMAGED_ID)

CLASS_WEIGHTS = (0.5, 4.0, 4.0, 4.0, 3.0, 1.0)
IMAGE_SIZE = 1024
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLIT_NAMES = ("train", "val", "test")
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
VARIANTS_PER_LEAF = 3
PENDING = "PENDING"
TRAINABLE_ROLE = "trainable"
EXTERNAL_ROLE = "locked_external"

CLASS_COLORS = {
    0: (0, 0, 0),
    1: (220, 50, 50),
    2: (230, 140, 40),
    3: (120, 70, 160),
    4: (50, 150, 50),
    5: (50, 100, 220),
}
SCHEMA_NAME = "analysis-v6"
REQUIRED_HUMAN_CLASSES = (
    "marginal_damage",
    "lamina_damage",
    "necrotic_damage",
    "frass_or_dirt",
    "undamaged_leaf",
)
