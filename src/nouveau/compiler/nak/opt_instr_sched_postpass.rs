// Copyright © 2024 Valve Corporation
// SPDX-License-Identifier: MIT

use crate::ir::*;
use crate::opt_instr_sched_common::*;
use crate::reg_tracker::RegRefIterable;
use crate::reg_tracker::RegTracker;
use std::cmp::Reverse;
use std::cmp::max;
use std::collections::BinaryHeap;

struct RegUse<T: Clone> {
    reads: Vec<T>,
    write: Option<T>,
}

impl<T: Clone> RegUse<T> {
    pub fn new() -> Self {
        RegUse {
            reads: Vec::new(),
            write: None,
        }
    }

    pub fn add_read(&mut self, dep: T) {
        self.reads.push(dep);
    }

    pub fn set_write(&mut self, dep: T) {
        self.write = Some(dep);
        self.reads.clear();
    }
}

fn generate_dep_graph(sm: &ShaderModelInfo, instrs: &[Instr]) -> DepGraph {
    let mut g = DepGraph::new((0..instrs.len()).map(|_| Default::default()));

    // Maps registers to RegUse<ip, src_dst_idx>.  Predicates are
    // represented by src_idx = usize::MAX.
    let mut uses: Box<RegTracker<RegUse<(usize, usize)>>> =
        Box::new(RegTracker::new_with(&|| RegUse::new()));

    let mut mem_deps = MemDepTracker::new();
    let mut last_barrier_op = None;

    for ip in (0..instrs.len()).rev() {
        let instr = &instrs[ip];

        if let Some(bar_ip) = last_barrier_op {
            g.add_edge(ip, bar_ip, EdgeLabel { latency: 0 });
        }

        match side_effect_type(&instr.op) {
            SideEffect::None => (),
            SideEffect::Barrier => {
                let last_ip = last_barrier_op.unwrap_or(instrs.len());
                for other_ip in (ip + 1)..last_ip {
                    g.add_edge(ip, other_ip, EdgeLabel { latency: 0 });
                }
                mem_deps.clear();
                last_barrier_op = Some(ip);
            }
            se @ (SideEffect::MemRead(_) | SideEffect::MemWrite(_)) => {
                mem_deps.add_reverse(&mut g, ip, se);
            }
        }

        uses.for_each_instr_dst_mut(instr, |i, u| {
            if let Some((w_ip, w_dst_idx)) = u.write {
                let mut latency = sm.waw_latency(
                    &instr.op,
                    i,
                    !instr.pred.pred_ref.is_none(),
                    &instrs[w_ip].op,
                    w_dst_idx,
                );
                if sm.op_needs_scoreboard(&instr.op) {
                    // Barriers take two cycles to become active
                    latency = max(latency, 2);
                }
                g.add_edge(ip, w_ip, EdgeLabel { latency });
            }

            for &(r_ip, r_src_idx) in &u.reads {
                let mut latency = if r_src_idx == usize::MAX {
                    sm.paw_latency(&instr.op, i)
                } else {
                    sm.raw_latency(&instr.op, i, &instrs[r_ip].op, r_src_idx)
                };

                latency =
                    max(latency, estimate_variable_latency(sm, &instr.op));

                g.add_edge(ip, r_ip, EdgeLabel { latency });
            }
        });
        uses.for_each_instr_src_mut(instr, |i, u| {
            if let Some((w_ip, w_dst_idx)) = u.write {
                let mut latency =
                    sm.war_latency(&instr.op, i, &instrs[w_ip].op, w_dst_idx);
                if sm.op_needs_scoreboard(&instr.op) {
                    // Barriers take two cycles to become active
                    latency = max(latency, 2);
                }
                g.add_edge(ip, w_ip, EdgeLabel { latency });
            }
        });

        uses.for_each_instr_pred_mut(instr, |u| {
            if let Some((w_ip, _)) = u.write {
                g.add_edge(ip, w_ip, EdgeLabel { latency: 0 });
            }
        });

        // We're iterating in reverse, so writes are logically first
        uses.for_each_instr_dst_mut(instr, |i, c| {
            c.set_write((ip, i));
        });
        uses.for_each_instr_pred_mut(instr, |c| {
            c.add_read((ip, usize::MAX));
        });
        uses.for_each_instr_src_mut(instr, |i, c| {
            c.add_read((ip, i));
        });

        // Initialize this node's distance to the end
        let mut ready_cycle = (0..instr.dsts().len())
            .map(|i| sm.worst_latency(&instr.op, i))
            .max()
            .unwrap_or(0);

        let var_latency = estimate_variable_latency(sm, &instr.op)
            + sm.exec_latency(&instrs[instrs.len() - 1].op);
        ready_cycle = max(ready_cycle, var_latency);

        let label = &mut g.nodes[ip].label;
        label.exec_latency = sm.exec_latency(&instr.op);
        label.ready_cycle = ready_cycle;
    }

    g
}

fn new_future_ready_instr<E>(
    g: &graph::Graph<NodeLabel, E>,
    i: usize,
) -> FutureReadyInstr {
    let label = &g.nodes[i].label;
    // NodeLabel::ready_cycle is the earliest beginning cycle for the
    // instruction, but we need the earliest end cycle for the instruction.
    let ready_cycle = label.ready_cycle.saturating_sub(label.exec_latency);
    FutureReadyInstr {
        ready_cycle: Reverse(ready_cycle),
        index: i,
    }
}

fn generate_order(
    g: &mut DepGraph,
    init_ready_list: Vec<usize>,
) -> (Vec<usize>, u64) {
    let mut ready_instrs: BinaryHeap<ReadyInstr> = BinaryHeap::new();
    let mut future_ready_instrs: BinaryHeap<FutureReadyInstr> = init_ready_list
        .into_iter()
        .map(|i| new_future_ready_instr(g, i))
        .collect();

    let mut current_cycle = 0u32;
    let mut instr_order = Vec::with_capacity(g.nodes.len());
    loop {
        // Move ready instructions to the ready list
        loop {
            let Some(fri) = future_ready_instrs.peek() else {
                break;
            };
            if current_cycle < fri.ready_cycle.0 {
                break;
            }
            ready_instrs.push(ReadyInstr::new(g, fri.index));
            future_ready_instrs.pop();
        }

        // Pick a ready instruction
        let next_idx = match ready_instrs.pop() {
            None => match future_ready_instrs.peek() {
                None => break, // Both lists are empty. We're done!
                Some(&FutureReadyInstr {
                    ready_cycle: Reverse(ready_cycle),
                    ..
                }) => {
                    // Fast-forward time to when the next instr is ready
                    assert!(ready_cycle > current_cycle);
                    current_cycle = ready_cycle;
                    continue;
                }
            },
            Some(ReadyInstr { index, .. }) => index,
        };

        // Schedule the instuction
        instr_order.push(next_idx);
        current_cycle += g.nodes[next_idx].label.exec_latency;

        let outgoing_edges =
            std::mem::take(&mut g.nodes[next_idx].outgoing_edges);
        for edge in outgoing_edges.into_iter() {
            let dep_instr = &mut g.nodes[edge.head_idx].label;
            dep_instr.ready_cycle =
                max(dep_instr.ready_cycle, current_cycle + edge.label.latency);
            dep_instr.num_uses -= 1;
            if dep_instr.num_uses == 0 {
                future_ready_instrs
                    .push(new_future_ready_instr(g, edge.head_idx));
            }
        }
    }

    (instr_order, u64::from(current_cycle))
}

fn sched_buffer(
    sm: &ShaderModelInfo,
    instrs: Vec<Instr>,
) -> (impl Iterator<Item = Instr> + use<>, u64) {
    let mut g = generate_dep_graph(sm, &instrs);
    let init_ready_list = calc_statistics(&mut g);
    // save_graphviz(&instrs, &g).unwrap();
    g.reverse();
    let (new_order, cycle_count) = generate_order(&mut g, init_ready_list);

    // Apply the new instruction order
    let mut instrs: Vec<Option<Instr>> = instrs.into_iter().map(Some).collect();
    let instrs = new_order.into_iter().rev().map(move |i| {
        std::mem::take(&mut instrs[i]).expect("Instruction scheduled twice")
    });
    (instrs, cycle_count)
}

impl Function {
    pub fn opt_instr_sched_postpass(&mut self, sm: &ShaderModelInfo) -> u64 {
        let mut num_static_cycles = 0u64;
        for i in 0..self.blocks.len() {
            let block = &mut self.blocks[i];

            let orig_instr_count = block.instrs.len();
            let instrs = std::mem::take(&mut block.instrs);
            let (instrs, cycle_count) = sched_buffer(sm, instrs);
            block.instrs = instrs.collect();
            assert_eq!(orig_instr_count, block.instrs.len());

            let block_weight = estimate_block_weight(&self.blocks, i);
            num_static_cycles = cycle_count
                .checked_mul(block_weight)
                .expect("Cycle count estimate overflow")
                .checked_add(num_static_cycles)
                .expect("Cycle count estimate overflow");
        }
        num_static_cycles
    }
}

impl Shader<'_> {
    /// Post-RA instruction scheduling
    ///
    /// Uses the popular latency-weighted-depth heuristic.
    /// See eg. Cooper & Torczon's "Engineering A Compiler", 3rd ed.
    /// Chapter 12.3 "Local scheduling"
    pub fn opt_instr_sched_postpass(&mut self) {
        self.info.num_static_cycles = 0;
        for f in &mut self.functions {
            self.info.num_static_cycles += f.opt_instr_sched_postpass(self.sm);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execution_predicate_reads_precede_overwrites() {
        let sm = ShaderModelInfo::new(75, 48, 16, 65536);
        for uniform in [false, true] {
            let rf = if uniform { RegFile::UGPR } else { RegFile::GPR };
            let pf = if uniform {
                RegFile::UPred
            } else {
                RegFile::Pred
            };
            for inverted in [false, true] {
                let guard = |idx| Pred {
                    pred_ref: RegRef::new(pf, idx, 1).into(),
                    pred_inv: inverted,
                };
                let mov = |dst, src| {
                    let mut instr = Instr::new(OpMov {
                        dst: RegRef::new(rf, dst, 1).into(),
                        src: RegRef::new(rf, src, 1).into(),
                        quad_lanes: 0xf,
                    });
                    instr.pred = guard(0);
                    instr
                };
                for writer_guard in [None, Some(0), Some(1)] {
                    let mut write = Instr::new(OpISetP {
                        dst: RegRef::new(pf, 0, 1).into(),
                        set_op: PredSetOp::And,
                        cmp_op: IntCmpOp::Eq,
                        cmp_type: IntCmpType::U32,
                        ex: false,
                        srcs: [RegRef::new(rf, 2, 1).into(), 0.into()],
                        accum: true.into(),
                        low_cmp: false.into(),
                    });
                    if let Some(idx) = writer_guard {
                        write.pred = guard(idx);
                    }
                    let instrs = vec![mov(0, 1), write, mov(3, 4)];
                    let (scheduled, _) = sched_buffer(&sm, instrs);
                    let order: Vec<_> = scheduled
                        .map(|instr| match instr.op {
                            Op::Mov(op) => op.dst.as_reg().unwrap().base_idx(),
                            Op::ISetP(_) => 2,
                            _ => panic!("Unexpected instruction"),
                        })
                        .collect();
                    assert_eq!(
                        order,
                        [0, 2, 3],
                        "uniform={uniform}, inverted={inverted}, writer_guard={writer_guard:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn interleaves_equal_chains_without_stalls() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let mut instrs = Vec::new();
        for _step in 0..4 {
            for r in 0..8 {
                let dst = RegRef::new(RegFile::GPR, r, 1);
                let b = RegRef::new(RegFile::GPR, 8 + (r & 1), 1);
                let c = RegRef::new(RegFile::GPR, 10 + ((r >> 1) & 1), 1);
                instrs.push(Instr::new(OpFFma {
                    dst: dst.into(),
                    srcs: [dst.into(), b.into(), c.into()],
                    saturate: false,
                    rnd_mode: FRndMode::NearestEven,
                    ftz: true,
                    dnz: false,
                }));
            }
        }

        let (scheduled, cycle_count) = sched_buffer(&sm, instrs);
        let dsts: Vec<u32> = scheduled
            .map(|instr| match instr.op {
                Op::FFma(op) => op.dst.as_reg().unwrap().base_idx(),
                _ => panic!("Unexpected instruction"),
            })
            .collect();

        let mut first_eight = dsts[..8].to_vec();
        first_eight.sort();
        assert_eq!(first_eight, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(
            cycle_count <= 32 + 5,
            "Expected no internal stalls, got cycle_count={cycle_count}"
        );
    }

    #[test]
    fn mem_dep_tracker_splits_disjoint_spaces_and_reads() {
        let ldg = |dst_idx, addr_idx| {
            Instr::new(OpLd {
                dst: RegRef::new(RegFile::GPR, dst_idx, 1).into(),
                addr: RegRef::new(RegFile::GPR, addr_idx, 2).into(),
                uniform_addr: SrcRef::Zero.into(),
                pred: SrcRef::True.into(),
                offset: 0,
                stride: OffsetStride::X1,
                access: MemAccess {
                    mem_type: MemType::B32,
                    space: MemSpace::Global(MemAddrType::A64),
                    order: MemOrder::Weak,
                    eviction_priority: MemEvictionPriority::Normal,
                },
            })
        };
        let lds = |dst_idx, addr_idx| {
            Instr::new(OpLd {
                dst: RegRef::new(RegFile::GPR, dst_idx, 1).into(),
                addr: RegRef::new(RegFile::GPR, addr_idx, 1).into(),
                uniform_addr: SrcRef::Zero.into(),
                pred: SrcRef::True.into(),
                offset: 0,
                stride: OffsetStride::X1,
                access: MemAccess {
                    mem_type: MemType::B32,
                    space: MemSpace::Shared,
                    order: MemOrder::Strong(MemScope::CTA),
                    eviction_priority: MemEvictionPriority::Normal,
                },
            })
        };
        let sts = |addr_idx, data_idx| {
            Instr::new(OpSt {
                addr: RegRef::new(RegFile::GPR, addr_idx, 1).into(),
                data: RegRef::new(RegFile::GPR, data_idx, 1).into(),
                uniform_addr: SrcRef::Zero.into(),
                offset: 0,
                stride: OffsetStride::X1,
                access: MemAccess {
                    mem_type: MemType::B32,
                    space: MemSpace::Shared,
                    order: MemOrder::Strong(MemScope::CTA),
                    eviction_priority: MemEvictionPriority::Normal,
                },
            })
        };
        let ldl = |dst_idx, addr_idx| {
            Instr::new(OpLd {
                dst: RegRef::new(RegFile::GPR, dst_idx, 1).into(),
                addr: RegRef::new(RegFile::GPR, addr_idx, 1).into(),
                uniform_addr: SrcRef::Zero.into(),
                pred: SrcRef::True.into(),
                offset: 0,
                stride: OffsetStride::X1,
                access: MemAccess {
                    mem_type: MemType::B32,
                    space: MemSpace::Local,
                    order: MemOrder::Strong(MemScope::CTA),
                    eviction_priority: MemEvictionPriority::Normal,
                },
            })
        };
        let stl = |addr_idx, data_idx| {
            Instr::new(OpSt {
                addr: RegRef::new(RegFile::GPR, addr_idx, 1).into(),
                data: RegRef::new(RegFile::GPR, data_idx, 1).into(),
                uniform_addr: SrcRef::Zero.into(),
                offset: 0,
                stride: OffsetStride::X1,
                access: MemAccess {
                    mem_type: MemType::B32,
                    space: MemSpace::Local,
                    order: MemOrder::Strong(MemScope::CTA),
                    eviction_priority: MemEvictionPriority::Normal,
                },
            })
        };
        let stg = |addr_idx, data_idx| {
            Instr::new(OpSt {
                addr: RegRef::new(RegFile::GPR, addr_idx, 2).into(),
                data: RegRef::new(RegFile::GPR, data_idx, 1).into(),
                uniform_addr: SrcRef::Zero.into(),
                offset: 0,
                stride: OffsetStride::X1,
                access: MemAccess {
                    mem_type: MemType::B32,
                    space: MemSpace::Global(MemAddrType::A64),
                    order: MemOrder::Weak,
                    eviction_priority: MemEvictionPriority::Normal,
                },
            })
        };

        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        // 0: LDG, 1: STG, 2: LDG, 3: LDS, 4: LDS, 5: STS, 6: STS, 7: LDL, 8: LDL, 9: STL
        let instrs = vec![
            ldg(0, 10),
            stg(12, 14),
            ldg(1, 16),
            lds(2, 18),
            lds(3, 19),
            sts(20, 21),
            sts(22, 23),
            ldl(4, 24),
            ldl(5, 25),
            stl(26, 27),
        ];
        let g = generate_dep_graph(&sm, &instrs);
        let has_edge = |a: usize, b: usize| {
            g.nodes[a].outgoing_edges.iter().any(|e| e.head_idx == b)
        };
        // Global read/write ordering preserved
        assert!(has_edge(0, 1));
        assert!(has_edge(1, 2));
        // Consecutive LDS reads do NOT serialize
        assert!(!has_edge(3, 4));
        // LDS vs STS and STS vs STS DO serialize
        assert!(has_edge(3, 5));
        assert!(has_edge(4, 5));
        assert!(has_edge(5, 6));
        // Shared is independent of Global
        assert!(!has_edge(0, 3));
        assert!(!has_edge(1, 3));
        assert!(!has_edge(1, 5));
        assert!(!has_edge(2, 3));
        // Consecutive LDL reads do NOT serialize; LDL vs STL serializes
        assert!(!has_edge(7, 8));
        assert!(has_edge(7, 9));
        assert!(has_edge(8, 9));
        // Local is independent of Global and Shared
        assert!(!has_edge(1, 7));
        assert!(!has_edge(5, 7));
        assert!(!has_edge(6, 9));
    }
}
