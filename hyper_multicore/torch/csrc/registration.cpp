/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * PyTorch out-of-tree operator registration for MoE-FFN operators.
 * Registers into the 'hyper_multicore' namespace — does NOT modify aten:: or op-plugin.
 *
 * The packaged adapter is loaded lazily through torch.ops.load_library().
 * Static initializers register the operators, which are then called as:
 *   torch.ops.hyper_multicore.mega_moe(...)
 *   torch.ops.hyper_multicore.mega_moe_grad(...)
 */
#include <torch/library.h>

TORCH_LIBRARY(hyper_multicore, m) {
  m.def("moe_token_permute_out(Tensor tokens, Tensor indices, Tensor(a!) output, Tensor(b!) mapping) "
        "-> (Tensor(a!), Tensor(b!))");
  m.def(
    "mega_moe_unpermute_grad_out(Tensor permuted_tokens, Tensor grad_output, "
    "Tensor sorted_indices, Tensor probs, Tensor(a!) grad_permuted, Tensor(b!) grad_probs) "
    "-> (Tensor(a!), Tensor(b!))");
  m.def("mega_moe_transport_version() -> int", []() -> int64_t { return 2; });
  m.def("worker_queue_layout_version() -> int", []() -> int64_t { return 5; });
  // -------------------------------------------------------------------------
#ifdef HMC_MOE_BF16
  // mega_moe: MoE-FFN forward operator (wraps aclnnHyperMegaMoe)
  //
  // Output buffers written in-place:
  //   dispatch_target, up_proj_y, swiglu_out, down_proj_y, combine_target.
  // All buffers must be pre-allocated by the caller.
  // -------------------------------------------------------------------------
  m.def(
    "mega_moe("
    "  Tensor(a!) dispatch_target,"
    "  Tensor dispatch_target_off,"
    "  Tensor dispatch_src,"
    "  Tensor dispatch_src_off,"
    "  Tensor dispatch_size,"
    "  Tensor up_proj_weight,"
    "  Tensor up_proj_glist,"
    "  Tensor(b!) up_proj_y,"
    "  Tensor(c!) swiglu_out,"
    "  Tensor down_proj_weight,"
    "  Tensor down_proj_glist,"
    "  Tensor(d!) down_proj_y,"
    "  Tensor(e!) combine_target,"
    "  Tensor combine_target_off,"
    "  Tensor combine_src_off,"
    "  Tensor combine_size,"
    "  Tensor gmm_workspace,"
    "  Tensor up_proj_tiling,"
    "  Tensor swiglu_tiling,"
    "  Tensor down_proj_tiling,"
    "  Tensor runtime_config,"
    "  Tensor all_event_counters,"
    "  Tensor diagnostic_buffer,"
    "  int rank_id,"
    "  int ep,"
    "  int expert_num,"
    "  int hidden_size,"
    "  int seq_size"
    ") -> (Tensor(a!), Tensor(b!), Tensor(c!), Tensor(d!), Tensor(e!))");

  // -------------------------------------------------------------------------
  // mega_moe_grad: MoE-FFN backward operator (wraps aclnnHyperMegaMoeGrad)
  //
  // Output buffers written in-place:
  //   dispatch_target, hidden_dw, act_grad_y, grad_gate,
  //   gate_dx, grad_x, permute_out, gate_dw.
  // All buffers must be pre-allocated by the caller.
  // -------------------------------------------------------------------------
  m.def(
    "mega_moe_grad("
    "  Tensor(a!) dispatch_target,"
    "  Tensor dispatch_target_off,"
    "  Tensor dy,"
    "  Tensor dispatch_src_off,"
    "  Tensor dispatch_size,"
    "  Tensor hidden,"
    "  Tensor(b!) hidden_dw,"
    "  Tensor w2,"
    "  Tensor(c!) act_grad_y,"
    "  Tensor gate,"
    "  Tensor(d!) grad_gate,"
    "  Tensor w1,"
    "  Tensor(a!) gate_dx,"
    "  Tensor(f!) grad_x,"
    "  Tensor combine_target_off,"
    "  Tensor combine_src_off,"
    "  Tensor combine_size,"
    "  Tensor(g!) permute_out,"
    "  Tensor(h!) gate_dw,"
    "  Tensor group_list,"
    "  Tensor act_grad_tiling,"
    "  Tensor gate_grad_tiling,"
    "  Tensor w1_grad_tiling,"
    "  Tensor w2_grad_tiling,"
    "  Tensor swiglu_grad_tiling,"
    "  Tensor gmm_workspace,"
    "  Tensor swiglu_grad_workspace,"
    "  Tensor runtime_config,"
    "  Tensor all_event_counters,"
    "  Tensor diagnostic_buffer,"
    "  int rank_id,"
    "  int ep,"
    "  int expert_num,"
    "  int hidden_size,"
    "  int seq_size"
    ") -> (Tensor(a!), Tensor(b!), Tensor(c!), Tensor(d!), Tensor(a!), Tensor(f!), Tensor(g!), Tensor(h!))");
#endif
}
