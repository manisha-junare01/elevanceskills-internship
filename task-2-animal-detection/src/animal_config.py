from utils import load_config

_config = load_config()

ANIMAL_CLASSES = list(_config["classes"])
CARNIVOROUS_CLASSES = {name.lower() for name in _config["carnivorous"]}

_unknown = CARNIVOROUS_CLASSES - {name.lower() for name in ANIMAL_CLASSES}
if _unknown:
    raise ValueError(f"config.yaml: carnivorous names not in classes: {_unknown}")

# OpenCV uses Blue, Green, Red order
RED = (0, 0, 255)
GREEN = (0, 170, 0)
