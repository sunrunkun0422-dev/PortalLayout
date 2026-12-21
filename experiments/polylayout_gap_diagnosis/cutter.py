"""Load the exact OmniCV fork pinned by MultiViewRoomLayout."""
import sys
import numpy as np
from common import VENDOR, MVR
sys.path[:0]=[str(VENDOR/'OmniCV-Lib'),str(MVR)]
if 'bool' not in vars(np):
    np.bool=np.bool_
from mvrl.pano_to_persp_2d3ds import create_perspective_views, Ry
