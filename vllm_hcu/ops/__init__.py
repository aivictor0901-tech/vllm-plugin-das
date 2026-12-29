# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import os

# On 0.33 hcu_adapter already owns the global operator registrations.
# Step5 still imports its model-local kernels from the ops.step5 package.
if os.environ.get("HCU_STEP5_PD") != "1":
    from . import rotary_embedding
    from . import silu_and_mul
    from . import gemma_rms_norm
    from . import rms_norm
    from . import rms_norm_gated
