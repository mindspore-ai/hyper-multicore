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
"""Compile actual request batching against a recording transport test double.

These CPU tests prove coverage, staging ownership and post/quiet ordering. They
cannot prove device DMA completion, hardware performance or CANN compilation.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

from tests.common.native_sources import native_source

STUB = r'''
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#define __aicore__
#define __ubuf__
#define GM_ADDR uint8_t*
#define ACLSHMEM_UDMA_MTE_STAGING_UB_SIZE 256
namespace AscendC {
enum class TPosition { VECOUT, VECCALC };
inline void Trap() { throw std::runtime_error("Trap"); }
struct Tensor { uint8_t* p; uint8_t* GetPhyAddr() { return p; } };
template<TPosition P> struct TBuf {
  std::vector<uint8_t> data;
  template<typename T> Tensor Get() { return {data.data()}; }
};
struct TPipe {
  static inline uint8_t* staging_end = nullptr;
  template<TPosition P> void InitBuffer(TBuf<P>& b, uint32_t bytes) {
    b.data.resize(bytes);
    staging_end = b.data.data() + bytes;
  }
};
}
struct Operation { uint8_t* dst; uint8_t* src; uint8_t* scratch; uint32_t bytes; int peer; uint32_t qp; };
inline std::vector<Operation> pending;
inline std::vector<Operation> completed;
inline uint32_t configured_qps=4;
inline int max_pending=0;
inline void post(uint8_t* dst,uint8_t* src,uint8_t* scratch,uint32_t bytes,int peer,uint32_t qp) {
  if (std::any_of(pending.begin(),pending.end(),[&](auto& x){ return x.scratch==scratch; }))
    throw std::runtime_error("Live staging slot reused");
  pending.push_back({dst,src,scratch,bytes,peer,qp});
  max_pending=std::max(max_pending,static_cast<int>(pending.size()));
}
template<typename T> void aclshmemx_udma_qp_get_nbi(
    uint8_t* d,uint8_t* s,uint8_t* u,uint32_t n,int p,uint32_t q,int) { post(d,s,u,n,p,q); }
template<typename T> void aclshmemx_udma_qp_put_nbi(
    uint8_t* d,uint8_t* s,uint8_t* u,uint32_t n,int p,uint32_t q,int) { post(d,s,u,n,p,q); }
struct aclshmemx_submit_state_t { std::vector<Operation> operations; };
struct aclshmemx_defer_t { aclshmemx_submit_state_t& state; };
struct aclshmemx_submit_t { aclshmemx_submit_state_t& state; };
template<typename T> void aclshmemx_udma_qp_get_nbi(
    uint8_t* d,uint8_t* s,uint8_t* u,uint32_t n,int p,uint32_t q,int,aclshmemx_defer_t action) {
  auto& operations=action.state.operations;
  auto* slot=u + operations.size()*64;
  if (slot + 64 > AscendC::TPipe::staging_end) throw std::runtime_error("Staging overflow");
  operations.push_back({d,s,slot,n,p,q});
}
template<typename T> void aclshmemx_udma_qp_get_nbi(
    uint8_t* d,uint8_t* s,uint8_t* u,uint32_t n,int p,uint32_t q,int event,aclshmemx_submit_t action) {
  aclshmemx_udma_qp_get_nbi<T>(d,s,u,n,p,q,event,aclshmemx_defer_t{action.state});
  for (const auto& op:action.state.operations) post(op.dst,op.src,op.scratch,op.bytes,op.peer,op.qp);
  action.state.operations.clear();
}
template<typename T, typename Submit> void aclshmemx_udma_qp_put_nbi(
    uint8_t* d,uint8_t* s,uint8_t* u,uint32_t n,int p,uint32_t q,int event,Submit action) {
  aclshmemx_udma_qp_get_nbi<T>(d,s,u,n,p,q,event,action);
}
inline void aclshmemx_udma_qp_quiet(int peer,uint32_t qp) {
  for (auto i=pending.begin();i!=pending.end();) {
    if (i->peer==peer && i->qp==qp) { completed.push_back(*i); i=pending.erase(i); }
    else ++i;
  }
}
namespace hyper_multicore::shmem::data_plane {
inline uint32_t udma_qp_count() { return configured_qps; }
inline int my_pe() { return 0; }
}
'''
PROGRAM = r'''
#define __NPU_ARCH__ 3510
#include "data_plane/dual_qp_rma.h"
#include "data_plane/udma_gather.h"
#include <iostream>
using namespace hyper_multicore::shmem::data_plane;
void check(bool value) { if(!value) throw std::runtime_error("assertion failed"); }

template<bool IsGet=true> void check_gather(const std::vector<uint32_t>& spans, uint32_t expected_qp0_rows,
                                          bool dual_qp, bool packed_scale=false) {
  constexpr uint32_t row_bytes=7168*2;
  std::vector<uint32_t> tokens;
  for (uint32_t count:spans) {
    uint32_t token=tokens.empty()?0:tokens.back()+3;
    for (uint32_t row=0;row<count;++row) tokens.push_back(token+row);
  }
  std::vector<uint8_t> source((tokens.back()+1)*row_bytes);
  std::vector<uint8_t> destination(tokens.size()*row_bytes);
  auto span=[&](uint32_t begin,uint32_t limit) {
    auto end=begin+1;
    for (;end<limit && tokens[end]==tokens[begin]+end-begin;++end) {}
    return UdmaSpan{destination.data()+begin*row_bytes,source.data()+tokens[begin]*row_bytes,
                    (end-begin)*row_bytes,end};
  };
  uint8_t scale_input[512], scale_output[512];
  const UdmaSpan scale{scale_output,scale_input,512,static_cast<uint32_t>(tokens.size())};
  AscendC::TPipe pipe;
  completed.clear();max_pending=0;
  gather_udma_complete<IsGet>(tokens.size(),row_bytes,1,dual_qp,pipe,span,packed_scale?&scale:nullptr);
  const auto expected=spans.size()+packed_scale;
  check(pending.empty() && completed.size()==expected);
  check(max_pending==static_cast<int>(expected));
  uint32_t cursor=0;
  for (size_t i=0;i<spans.size();++i) {
    const auto& op=completed[i];
    check(op.bytes==spans[i]*row_bytes && op.dst==destination.data()+cursor*row_bytes);
    check(op.src==source.data()+tokens[cursor]*row_bytes);
    check(op.qp==static_cast<uint32_t>(cursor>=expected_qp0_rows));
    cursor+=spans[i];
  }
  if (packed_scale) {
    const auto& op=completed.back();
    check(op.dst==scale_output && op.src==scale_input && op.bytes==512);
    check(op.qp==static_cast<uint32_t>(expected_qp0_rows<tokens.size()));
  }
}

int main() {
  // Addresses are recorded, not dereferenced: exercise multi-batch transfers
  // without allocating GiB of test data or making out-of-range memory accesses.
  auto* base=reinterpret_cast<uint8_t*>(uint64_t{0x1000000000});
  for (uint64_t n : {0ULL,1ULL,31ULL,511ULL,512ULL,513ULL,896ULL*1024,
                     (1ULL<<28)-1,1ULL<<28,(1ULL<<28)+513,3ULL*(1ULL<<28)+1}) {
    for (uint32_t first_empty=0;first_empty<2;++first_empty) {
      UdmaByteRequest requests[2]{{base,base,n,1},{base,base,first_empty?0:n/2+1,2}};
      completed.clear();max_pending=0;
      put_peer_pair_complete(requests);
      check(pending.empty());
      for (const auto& r:requests) {
        uint64_t cursor=0;
        for(const auto& op:completed) if(op.peer==r.peer) {
          check(op.dst==r.destination+cursor && op.src==r.source+cursor);
          check(op.bytes>0 && op.qp<2 && op.bytes<=(1U<<28));
          cursor+=op.bytes;
        }
        check(cursor==r.bytes);
      }
      if(n>=1024 && !first_empty) check(max_pending==4);
    }
    completed.clear();
    transfer_dual_qp_complete<true,uint8_t>(base,base,n,1);
    uint64_t bytes=0;for(const auto& op:completed) bytes+=op.bytes;
    check(bytes==n && pending.empty());
  }
  configured_qps=1;
  bool rejected=false;
  try { transfer_dual_qp_complete<true,uint8_t>(base,base,1024,1); }
  catch(const std::runtime_error&) { rejected=true; }
  check(rejected);
  UdmaByteRequest indices[2]{{base,base,4096,1},{base,base,4096,33}};
  completed.clear();max_pending=0;
  get_peer_pair_complete(indices);
  check(pending.empty() && max_pending==2 && completed.size()==2);
  check(completed[0].qp==0 && completed[0].peer==1 && completed[1].qp==0 && completed[1].peer==33);

  check_gather(std::vector<uint32_t>(64,1),48,true);
  check_gather(std::vector<uint32_t>(128,1),96,true);
  check_gather({46,8,10},46,true);
  check_gather({40,10,14},50,true);
  check_gather({64},64,true);
  check_gather({60,4},60,true);
  check_gather({4,60},4,true);
  check_gather(std::vector<uint32_t>(128,1),128,false);
  check_gather(std::vector<uint32_t>(128,1),96,true,true);
  check_gather<false>({64},64,true,true);
  std::cout<<"dual-QP batching and completion contract PASS\n";
}
'''


def test_actual_dual_qp_request_batching(tmp_path):
    """Check peer batches and whole gather spans, with exact coverage and exclusive UB slots."""
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('g++ required for native transport protocol replay')
    stub = tmp_path / 'data_plane'
    stub.mkdir()
    (stub / 'rma.h').write_text(STUB, encoding='utf-8')
    headers = Path('sdk/include/hmc_sdk/comm/data_plane')
    for name in ('dual_qp_rma.h', 'dual_qp_split.h', 'udma_gather.h'):
        header = native_source(headers / name, stub)
        if header.parent != stub:
            shutil.copy2(header, stub)
    source = tmp_path / 'test.cpp'
    source.write_text(PROGRAM, encoding='utf-8')
    output = tmp_path / 'test'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(tmp_path),
                    str(source), '-o', str(output)], check=True)
    subprocess.run([str(output)], check=True, timeout=15)
