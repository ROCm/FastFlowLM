# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import sys
import os

# Add the parent directory to the path so we can import iron as a package
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iron.models import flint_40b_a2_5b_dense_config
from iron.model_config import get_model_config

model_config = get_model_config("FLINT_40B_A2_5B_DENSE")
print(model_config.D)