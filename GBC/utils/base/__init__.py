from .config_class import configclass
from . import math_utils
from .assets import PROJECT_ROOT_DIR, DATA_PATHS

# base_fk requires urdf_parser_py which may not be installed in all envs.
# Import it lazily so that math_utils and assets are available without the
# heavy robotics dep.  Code that needs RobotKinematics must import directly:
#   from GBC.utils.base.base_fk import RobotKinematics
try:
    from . import base_fk
except ImportError:
    pass