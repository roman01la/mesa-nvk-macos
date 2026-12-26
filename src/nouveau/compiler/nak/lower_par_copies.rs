// Copyright © 2022 Collabora, Ltd.
// SPDX-License-Identifier: MIT

use crate::{
    api::{DEBUG, GetDebugFlags},
    ir::*,
};

use rustc_hash::FxHashMap;

struct CopyNode {
    num_reads: usize,
    src: isize,
}

struct CopyGraph {
    nodes: Vec<CopyNode>,
}

impl CopyGraph {
    pub fn new() -> CopyGraph {
        CopyGraph { nodes: Vec::new() }
    }

    fn add_node(&mut self) -> usize {
        let node_idx = self.nodes.len();
        self.nodes.push(CopyNode {
            num_reads: 0,
            src: -1,
        });
        node_idx
    }

    fn num_reads(&self, node_idx: usize) -> usize {
        self.nodes[node_idx].num_reads
    }

    fn src(&self, node_idx: usize) -> Option<usize> {
        if self.nodes[node_idx].src < 0 {
            None
        } else {
            Some(self.nodes[node_idx].src.try_into().unwrap())
        }
    }

    fn add_edge(&mut self, dst_idx: usize, src_idx: usize) {
        // Disallow self-loops
        assert!(dst_idx != src_idx);

        // Each node has in-degree at most 1
        assert!(self.nodes[dst_idx].src == -1);
        self.nodes[dst_idx].src = src_idx.try_into().unwrap();
        self.nodes[src_idx].num_reads += 1;
    }

    fn del_edge(&mut self, dst_idx: usize, src_idx: usize) -> bool {
        assert!(self.nodes[dst_idx].src >= 0);
        self.nodes[dst_idx].src = -1;
        self.nodes[src_idx].num_reads -= 1;
        self.nodes[src_idx].num_reads == 0
    }
}

fn copy_needs_tmp(dst: &RegRef, src: &SrcRef) -> bool {
    if let Some(src_reg) = src.as_reg() {
        (dst.file() == RegFile::Mem && src_reg.file() != RegFile::GPR)
            || (dst.file() == RegFile::Bar && src_reg.file() == RegFile::Bar)
    } else {
        // Non-GPR to Mem copies need a temporary
        dst.file() == RegFile::Mem
    }
}

fn cycle_use_swap(pc: &OpParCopy, file: RegFile) -> bool {
    match file {
        RegFile::GPR => {
            if let Some(tmp) = &pc.tmp {
                debug_assert!(tmp.file() == RegFile::GPR);
                false
            } else {
                true
            }
        }
        RegFile::Bar | RegFile::Mem => {
            let tmp = &pc.tmp.expect("This copy needs a temporary");
            assert!(tmp.comps() >= 2, "Memory cycles need 2 temporaries");
            false
        }
        _ => true,
    }
}

fn lower_par_copy(pc: OpParCopy, sm: &ShaderModelInfo) -> MappedInstrs {
    let mut graph = CopyGraph::new();
    let mut vals = Vec::new();
    let mut reg_to_idx = FxHashMap::default();

    for (i, (dst, _)) in pc.dsts_srcs.iter().enumerate() {
        // Destinations must be pairwise unique
        let reg = dst.as_reg().unwrap();
        assert!(!reg_to_idx.contains_key(reg));

        // Everything must be scalar
        assert!(reg.comps() == 1);

        let node_idx = graph.add_node();
        assert!(node_idx == i && vals.len() == i);
        vals.push(SrcRef::from(*reg));
        reg_to_idx.insert(*reg, i);
    }

    for (dst_idx, (_, src)) in pc.dsts_srcs.iter().enumerate() {
        assert!(src.is_unmodified());
        let src = &src.src_ref;

        let src_idx = if let SrcRef::Reg(reg) = src {
            // Everything must be scalar
            assert!(reg.comps() == 1);

            *reg_to_idx.entry(*reg).or_insert_with(|| {
                let node_idx = graph.add_node();
                assert!(node_idx == vals.len());
                vals.push(src.clone());
                node_idx
            })
        } else {
            // We can't have bindless CBufs because we can't resolve cycles
            // containing one.
            assert!(src.get_reg().is_none());

            let node_idx = graph.add_node();
            assert!(node_idx == vals.len());
            vals.push(src.clone());
            node_idx
        };

        if dst_idx != src_idx {
            graph.add_edge(dst_idx, src_idx);
        }
    }

    let mut b = InstrBuilder::new(sm);

    let mut ready = Vec::new();
    for i in 0..pc.dsts_srcs.len() {
        if graph.num_reads(i) == 0 {
            ready.push(i);
        }
    }
    let mut tmp_val: Option<SrcRef> = None;
    let mut last_used_tmp = false;
    while !ready.is_empty() {
        let dst_idx = if last_used_tmp {
            if let Some(cached_src) = tmp_val.as_ref() {
                if let Some(pos) = ready.iter().rposition(|&idx| {
                    graph.src(idx).is_some_and(|s_idx| {
                        let d = vals[idx].as_reg().unwrap();
                        let s = &vals[s_idx];
                        copy_needs_tmp(d, s) && s == cached_src
                    })
                }) {
                    ready.remove(pos)
                } else {
                    ready.pop().unwrap()
                }
            } else {
                ready.pop().unwrap()
            }
        } else {
            ready.pop().unwrap()
        };

        if let Some(src_idx) = graph.src(dst_idx) {
            let dst = *vals[dst_idx].as_reg().unwrap();
            let src = vals[src_idx].clone();
            if copy_needs_tmp(&dst, &src) {
                let tmp = pc.tmp.expect("This copy needs a temporary").comp(0);
                if tmp_val.as_ref() != Some(&src) {
                    b.copy_to(tmp.into(), src.clone().into());
                    tmp_val = Some(src);
                }
                b.copy_to(dst.into(), tmp.into());
                last_used_tmp = true;
            } else {
                b.copy_to(dst.into(), src.into());
                last_used_tmp = false;
            }
            if tmp_val.as_ref() == Some(&SrcRef::Reg(dst)) {
                tmp_val = None;
                last_used_tmp = false;
            }
            if graph.del_edge(dst_idx, src_idx) {
                ready.push(src_idx);
            }
        }
    }

    // At this point, all we are left with in the graph are isolated nodes
    // (no edges) and cycles.
    //
    // Proof:
    //
    // Without loss of generality, we can assume that there are no isolated
    // nodes in the graph.  By construction, no node has in-degree more than 1
    // (that would indicate a duplicate destination).  The loop above ensures
    // that there are no nodes with an in-degree of 1 and an out-degree of 0.
    //
    // Suppose that there were a node with an in-degree of 0.  Then, because no
    // node has an in-degree greater than 1, the number of edges must be less
    // than the number of nodes.  This implies that there is some node N with
    // with out-degree of 0.  If N has an in-degree of 0 then it is isolated,
    // which is a contradiction.  If N has an in-degree of 1 then it is a node
    // with in-degree of 1 and out-degree of 0 which is also a contradiction.
    // Therefore, there are no nodes with in-degree of 0 and all nodes have an
    // in-degree of 1.
    //
    // Since all nodes have an in-degree of 1, no node has an out-degree of 0
    // and, because the sum of all in-degrees equals the sum of all out-degrees
    // (they both equal the number of edges), every node must also have an
    // out-degree of 1.  Therefore, the graph only contains cycles.
    //
    // QED
    for i in 0..pc.dsts_srcs.len() {
        if graph.src(i).is_none() {
            debug_assert!(graph.num_reads(i) == 0);
            continue;
        }

        let file = vals[i].as_reg().unwrap().file();
        if cycle_use_swap(&pc, file) {
            loop {
                let j = graph.src(i).unwrap();
                // We're part of a cycle so j also has a source
                let k = graph.src(j).unwrap();
                let j_reg = vals[j].as_reg().unwrap();
                let k_reg = vals[k].as_reg().unwrap();
                b.swap(*j_reg, *k_reg);
                graph.del_edge(i, j);
                graph.del_edge(j, k);
                if i == k {
                    // This was our last swap
                    break;
                } else {
                    graph.add_edge(i, k);
                }
            }
        } else {
            let pc_tmp = pc.tmp.expect("This copy needs a temporary");
            let tmp = pc_tmp.comp(0);

            let mut p = i;
            let mut p_reg = *vals[p].as_reg().unwrap();
            b.copy_to(tmp.into(), p_reg.into());

            loop {
                let j = graph.src(p).unwrap();
                if j == i {
                    break;
                }

                let j_reg = *vals[j].as_reg().unwrap();
                debug_assert!(j_reg.file() == file);

                if file == RegFile::Bar || file == RegFile::Mem {
                    let copy_tmp = pc_tmp.comp(1);
                    b.copy_to(copy_tmp.into(), j_reg.into());
                    b.copy_to(p_reg.into(), copy_tmp.into());
                } else {
                    b.copy_to(p_reg.into(), j_reg.into());
                }
                graph.del_edge(p, j);

                p = j;
                p_reg = j_reg;
            }

            b.copy_to(p_reg.into(), tmp.into());
            graph.del_edge(p, i);
        }
    }

    b.into_mapped_instrs()
}

impl Shader<'_> {
    pub fn lower_par_copies(&mut self) {
        let sm = self.sm;
        self.map_instrs(|instr, _| -> MappedInstrs {
            match instr.op {
                Op::ParCopy(pc) => {
                    assert!(instr.pred.is_true());
                    let mut instrs = MappedInstrs::new();
                    if DEBUG.annotate() {
                        instrs.push(Instr::new(OpAnnotate {
                            annotation: "par_copy lowered by lower_par_copy"
                                .into(),
                        }));
                    }
                    instrs.extend(lower_par_copy(*pc, sm));
                    instrs
                }
                _ => [instr].into(),
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_copies(
        instrs: &[Instr],
        init: &[(RegRef, u32)],
    ) -> FxHashMap<RegRef, u32> {
        let mut state: FxHashMap<RegRef, u32> = init.iter().copied().collect();
        for instr in instrs {
            match &instr.op {
                Op::Copy(copy) => {
                    let dst = *copy.dst.as_reg().unwrap();
                    let val = match copy.src.src_ref {
                        SrcRef::Zero => 0,
                        SrcRef::Imm32(v) => v,
                        SrcRef::Reg(r) => *state.get(&r).unwrap(),
                        _ => panic!("Unexpected src in test"),
                    };
                    state.insert(dst, val);
                }
                Op::Swap(swap) => {
                    let x = *swap.dsts[0].as_reg().unwrap();
                    let y = *swap.dsts[1].as_reg().unwrap();
                    let vx = *state.get(&x).unwrap();
                    let vy = *state.get(&y).unwrap();
                    state.insert(x, vy);
                    state.insert(y, vx);
                }
                _ => panic!("Unexpected op in lowered par_copy"),
            }
        }
        state
    }

    #[test]
    fn caches_repeated_tmp_const_to_mem() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let m0 = RegRef::new(RegFile::Mem, 0, 1);
        let m1 = RegRef::new(RegFile::Mem, 1, 1);
        let m2 = RegRef::new(RegFile::Mem, 2, 1);
        let m3 = RegRef::new(RegFile::Mem, 3, 1);
        let tmp = RegRef::new(RegFile::GPR, 32, 2);

        let mut pc = OpParCopy::new();
        pc.tmp = Some(tmp);
        pc.push(m0.into(), Src::ZERO);
        pc.push(m1.into(), 42u32.into());
        pc.push(m2.into(), Src::ZERO);
        pc.push(m3.into(), 42u32.into());

        let lowered = lower_par_copy(pc, &sm);
        let instrs: Vec<Instr> = lowered.into_iter().collect();

        // 2 tmp loads (0 and 42) + 4 Mem stores = 6 copies instead of 8
        assert_eq!(instrs.len(), 6);
        let final_state = eval_copies(&instrs, &[]);
        assert_eq!(final_state[&m0], 0);
        assert_eq!(final_state[&m1], 42);
        assert_eq!(final_state[&m2], 0);
        assert_eq!(final_state[&m3], 42);
    }

    #[test]
    fn preserves_semantics_with_ugpr_chain_and_mem_copies() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let m0 = RegRef::new(RegFile::Mem, 0, 1);
        let m1 = RegRef::new(RegFile::Mem, 1, 1);
        let u0 = RegRef::new(RegFile::UGPR, 0, 1);
        let u1 = RegRef::new(RegFile::UGPR, 1, 1);
        let tmp = RegRef::new(RegFile::GPR, 32, 2);

        let mut pc = OpParCopy::new();
        pc.tmp = Some(tmp);
        pc.push(m0.into(), u0.into());
        pc.push(u0.into(), u1.into());
        pc.push(m1.into(), u0.into());

        let lowered = lower_par_copy(pc, &sm);
        let instrs: Vec<Instr> = lowered.into_iter().collect();

        // 1 tmp load (u0) + 2 Mem stores + 1 u0=u1 copy = 4 copies
        assert_eq!(instrs.len(), 4);
        let final_state = eval_copies(&instrs, &[(u0, 111), (u1, 222)]);
        assert_eq!(final_state[&m0], 111);
        assert_eq!(final_state[&m1], 111);
        assert_eq!(final_state[&u0], 222);
    }

    #[test]
    fn skips_self_copy_and_lowers_gpr_cycle() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let r0 = RegRef::new(RegFile::GPR, 0, 1);
        let r1 = RegRef::new(RegFile::GPR, 1, 1);
        let r2 = RegRef::new(RegFile::GPR, 2, 1);
        let tmp = RegRef::new(RegFile::GPR, 32, 1);

        let mut pc = OpParCopy::new();
        pc.tmp = Some(tmp);
        pc.push(r0.into(), r1.into());
        pc.push(r1.into(), r0.into());
        pc.push(r2.into(), r2.into());

        let lowered = lower_par_copy(pc, &sm);
        let instrs: Vec<Instr> = lowered.into_iter().collect();

        assert_eq!(instrs.len(), 3);
        let final_state = eval_copies(&instrs, &[(r0, 10), (r1, 20), (r2, 30)]);
        assert_eq!(final_state[&r0], 20);
        assert_eq!(final_state[&r1], 10);
        assert_eq!(final_state[&r2], 30);
    }
}
