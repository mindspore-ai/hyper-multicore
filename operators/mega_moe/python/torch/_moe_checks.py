# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""MegaMoE Torch adapter checks."""

import torch


def check_adapter() -> None:
    """Verify the transport ABI and backward storage reuse contract."""
    if torch.ops.hyper_multicore.mega_moe_transport_version() != 2:
        raise RuntimeError("adapter transport ABI mismatch; rebuild the Torch adapter")
    # Torch exposes operator alias metadata through this private schema attribute.
    schema = torch.ops.hyper_multicore.mega_moe_grad.default._schema  # pylint: disable=protected-access
    dispatch_alias = schema.arguments[0].alias_info.before_set
    input_grad_alias = schema.arguments[12].alias_info.before_set
    if not dispatch_alias or dispatch_alias != input_grad_alias:
        raise RuntimeError("adapter does not declare backward dispatch storage reuse; "
                           "rebuild the Torch adapter")
