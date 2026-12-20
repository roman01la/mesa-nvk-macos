# SPDX-License-Identifier: MIT
"""Exercise the topology refit shader with randomized invocation order on CPU."""
import tempfile
import subprocess
from pathlib import Path
base = Path(__file__).resolve().parents[4]
bvh = base / 'src/nouveau/vulkan/bvh'
shader = (bvh / 'refit.comp').read_text()
shader=shader[shader.index('uint box_offset'):].replace('void main()', 'void dispatch()')
pre=r'''
#include <cmath>
#include <random>
#include <numeric>
#include <cassert>
#include <vector>
#include <algorithm>
#include <functional>
#include <cstdio>
#include "nvk_bvh_defines.h"
#undef REF
template<class T> using Ptr=T*;
#define REF(T) Ptr<T>
#define DEREF(x) (*(x))
#define OFFSET(ptr, delta) ((uintptr_t)(ptr) + (delta))
#define SIZEOF(T) uint(sizeof(T))
#define atomicAdd(x,a,...) ((x)+=(a),(x)-(a))
#define vec3(x) vec3{x,x,x}
float& comp(vec3 &v,int i){return i==0?v.x:i==1?v.y:v.z;}
using uint = uint32_t;
vec3 min(vec3 a,vec3 b) {for(int i=0;i<3;i++)comp(a,i)=std::min(comp(a,i),comp(b,i));return a;}
vec3 max(vec3 a,vec3 b) {for(int i=0;i<3;i++)comp(a,i)=std::max(comp(a,i),comp(b,i));return a;}
struct {uintptr_t src,ir; vk_ir_header *header;uint leaf_count,ir_stride,src_stride,pass;} pc;
struct Dim {uint x,y;};
Dim gl_GlobalInvocationID,gl_NumWorkGroups;
'''
test=r'''
int main(){
   std::mt19937 gen(71283);
   int ntests=0, checks=0;
   for(uint type:{0u,2u,3u}) for(uint n:{1u,2u,3u,4u,9u,15u,32u,63u,64u,65u,127u,128u,129u,1024u,4097u})
   for(int iter=0;iter<20;iter++) {
      uint active=iter==0?0:iter==1?1:iter<=10?n:gen()%n;
      uint count=std::max(active,2u)-1;
      uint irStride=type==0?sizeof(vk_ir_triangle_node):type==2?sizeof(vk_ir_instance_node):sizeof(vk_ir_aabb_node);
      uint srcStride=type==0?sizeof(nvk_bvh_triangle_node):type==2?sizeof(nvk_bvh_instance_node):sizeof(nvk_bvh_aabb_node);
      uint leaves=NVK_BVH_ROOT_NODE_OFFSET+count*sizeof(nvk_bvh_box_node);
      std::vector<unsigned char> src(leaves+n*srcStride), ir(n*irStride+count*sizeof(vk_ir_box_node),0xCD);
      auto hdr=(nvk_bvh_header*)src.data();
      hdr->leaf_nodes_offset=leaves;
      vk_ir_header header={};
      pc={(uintptr_t)src.data(),(uintptr_t)ir.data(),&header,n,irStride,srcStride,0};
      std::vector<uint> ids(n);
      std::iota(ids.begin(),ids.end(),0);std::shuffle(ids.begin(),ids.end(),gen);
      auto boxes=(nvk_bvh_box_node*)(src.data()+NVK_BVH_ROOT_NODE_OFFSET);
      for(uint i=0;i<n;i++) {
         auto leaf=(vk_ir_node*)(ir.data()+i*irStride);
         for(uint j=0;j<3;j++){
            float v=float(int(gen()%5000)-2500);
            comp(leaf->aabb.min,j)=v;
            comp(leaf->aabb.max,j)=v+float(gen()%25);
         }
      }
      uint ptr=0;
      std::function<uint(uint,uint)> make=[&](uint first,uint end)->uint {
         uint index=ptr++;
         auto &box=boxes[index];
         uint mid=end-first>1?first+1+gen()%(end-first-1):end;
         for(uint c=0;c<2;c++){
            uint a=c?mid:first,b=c?end:mid;
            box.children[c]=a==b?NVK_BVH_INVALID_NODE:b-a==1?((leaves+srcStride*ids[a])|type):make(a,b);
         }
         return (NVK_BVH_ROOT_NODE_OFFSET+index*sizeof(nvk_bvh_box_node))|1u;
      };
      make(0,active);
      assert(ptr==count);
      auto orig=src;
      std::vector<uint> tasks(std::max(n,2u)-1);std::iota(tasks.begin(),tasks.end(),0);
      gl_NumWorkGroups.x=1;
      for(pc.pass=0;pc.pass<2;pc.pass++) {
         std::shuffle(tasks.begin(),tasks.end(),gen);
         for(uint i:tasks){gl_GlobalInvocationID={i%64,i/64};dispatch();}
      }
      assert(src==orig && header.ir_internal_node_count==count);
      std::function<vk_aabb(uint)> check=[&](uint index)->vk_aabb {
         auto node=(vk_ir_box_node*)(ir.data()+box_offset(index,count));
         assert(node->flags==3);
         vk_aabb bounds={vec3(INFINITY),vec3(-INFINITY)};
         for(uint c=0;c<2;c++){
            uint id=node->children[c],off=id&~3u;
            uint packed=VK_BVH_INVALID_NODE;
            if(id!=VK_BVH_INVALID_NODE) {
               vk_aabb child;
               if((id&3u)==1u){
                  uint sub=count-1-(off-n*irStride)/sizeof(vk_ir_box_node);
                  assert(sub>index && sub<count);
                  child=check(sub);
                  packed=(NVK_BVH_ROOT_NODE_OFFSET+sub*sizeof(nvk_bvh_box_node))|1u;
               } else {
                  assert(off%irStride==0 && off/irStride<n);
                  child=((vk_ir_node*)(ir.data()+off))->aabb;
                  packed=(leaves+off/irStride*srcStride)|(id&3u);
               }
               bounds.min=min(bounds.min,child.min);bounds.max=max(bounds.max,child.max);
            }
            assert(packed==boxes[index].children[c]);
         }
         for(int j=0;j<3;j++){
            assert(comp(node->base.aabb.min,j)==comp(bounds.min,j));
            assert(comp(node->base.aabb.max,j)==comp(bounds.max,j));
         }
         ++checks;
         return bounds;
      };
      check(0);++ntests;
   }
   printf("PASS %d tree cases, %d internal boxes, links/bounds/count/source\n",ntests,checks);
}
'''
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    (path / 'test.cc').write_text(pre + shader + test)
    subprocess.run(['clang++', '-std=c++17', '-fsanitize=undefined,address',
                    '-I' + str(base / 'include'), '-I' + str(bvh),
                    '-I' + str(base / 'src/vulkan/runtime/bvh'),
                    'test.cc', '-o', 'test'], cwd=path, check=True)
    subprocess.run(['./test'], cwd=path, check=True)
