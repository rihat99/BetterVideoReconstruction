"""Folder of each dataset under the data root.

The folders are read when this module is imported. The data root is
`bvr.paths.data_root`.
"""

from bvr.paths import data_root

# The BEDLAM2 download, and our copy of it in the ClimbingVideos layout.
BEDLAM2 = data_root() / "BEDLAM2"
BEDLAM2_OUR = data_root() / "BEDLAM2_our"

# The ClimbingVideos scene database and its feature tree.
CLIMBING = data_root() / "ClimbingVideos"

# OpenCap LabValidation: the raw subjects and the imported clips.
LABVALIDATION = data_root() / "LabValidation_withVideos"

# The LAAS Parkour dataset.
PARKOUR = data_root() / "Parkour-dataset"

# The peter rig recordings.
PETER = data_root() / "peter"
