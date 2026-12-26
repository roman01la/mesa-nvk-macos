// Copyright © 2026 Collabora, Ltd.
// SPDX-License-Identifier: MIT

use crate::ir::*;
use crate::liveness::{Liveness, SimpleLiveness};
use crate::opt_instr_sched_common::estimate_block_weight;
use crate::opt_instr_sched_prepass::{
    SW_RESERVED_GPRS, next_occupancy_cliff_with_reserved,
};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::{Reverse, max, min};

const GPR_MARGIN: i32 = 2;
const UGPR_MARGIN: i32 = 8;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CopySrcKey {
    Zero,
    Imm32(u32),
    CBufBinding(u8, u16),
    CBufBindless([SSAValue; 2], u16),
    SSA(SSAValue),
}

impl CopySrcKey {
    fn sort_key(&self) -> (u8, u32, u32, u32) {
        match *self {
            CopySrcKey::Zero => (0, 0, 0, 0),
            CopySrcKey::Imm32(v) => (1, v, 0, 0),
            CopySrcKey::CBufBinding(idx, off) => {
                (2, idx.into(), off.into(), 0)
            }
            CopySrcKey::CBufBindless(handle, off) => {
                (3, handle[0].idx(), handle[1].idx(), off.into())
            }
            CopySrcKey::SSA(ssa) => {
                (4, u8::from(ssa.file()).into(), ssa.idx(), 0)
            }
        }
    }

    fn into_src(self) -> Src {
        match self {
            CopySrcKey::Zero => Src::ZERO,
            CopySrcKey::Imm32(v) => v.into(),
            CopySrcKey::CBufBinding(idx, offset) => SrcRef::CBuf(CBufRef {
                buf: CBuf::Binding(idx),
                offset,
            })
            .into(),
            CopySrcKey::CBufBindless(handle, offset) => SrcRef::CBuf(CBufRef {
                buf: CBuf::BindlessSSA(handle),
                offset,
            })
            .into(),
            CopySrcKey::SSA(ssa) => ssa.into(),
        }
    }
}

struct CopyAnalysis {
    def_block: FxHashMap<SSAValue, usize>,
    ineligible: FxHashSet<SSAValue>,
    pin_block: FxHashMap<[SSAValue; 2], usize>,
    unpin_blocks: FxHashMap<SSAValue, Vec<usize>>,
}

fn op_forbids_copy_rewrite(op: &Op) -> bool {
    matches!(
        op,
        Op::Pin(_)
            | Op::Unpin(_)
            | Op::ParCopy(_)
            | Op::Swap(_)
            | Op::RegOut(_)
            | Op::PhiSrcs(_)
            | Op::SrcBar(_)
    )
}

fn collect_copy_analysis(f: &Function) -> CopyAnalysis {
    let mut def_block: FxHashMap<SSAValue, usize> = Default::default();
    let mut ineligible: FxHashSet<SSAValue> = Default::default();
    let mut pin_block: FxHashMap<[SSAValue; 2], usize> = Default::default();
    let mut unpin_blocks: FxHashMap<SSAValue, Vec<usize>> = Default::default();

    for (bi, b) in f.blocks.iter().enumerate() {
        for instr in &b.instrs {
            for dst in instr.dsts() {
                for &ssa in dst.iter_ssa() {
                    def_block.insert(ssa, bi);
                }
            }

            match &instr.op {
                Op::Pin(pin) => {
                    if let Dst::SSA(vec) = &pin.dst {
                        if vec.comps() == 2 {
                            pin_block.insert([vec[0], vec[1]], bi);
                        }
                    }
                }
                Op::Unpin(unpin) => {
                    if let SrcRef::SSA(vec) = &unpin.src.src_ref {
                        for &ssa in &vec[..] {
                            unpin_blocks.entry(ssa).or_default().push(bi);
                        }
                    }
                }
                _ => (),
            }

            let forbid_all = op_forbids_copy_rewrite(&instr.op);
            for src in instr.srcs() {
                match &src.src_ref {
                    SrcRef::SSA(vec) => {
                        if forbid_all || vec.comps() > 1 {
                            for &ssa in &vec[..] {
                                ineligible.insert(ssa);
                            }
                        }
                    }
                    SrcRef::CBuf(CBufRef {
                        buf: CBuf::BindlessSSA(vec),
                        ..
                    }) => {
                        for &ssa in &vec[..] {
                            ineligible.insert(ssa);
                        }
                    }
                    _ => (),
                }
            }
        }
    }

    CopyAnalysis {
        def_block,
        ineligible,
        pin_block,
        unpin_blocks,
    }
}

fn extract_eligible_copy(
    instr: &Instr,
    ineligible: &FxHashSet<SSAValue>,
) -> Option<(SSAValue, CopySrcKey)> {
    if !instr.pred.is_true() {
        return None;
    }
    let Op::Copy(copy) = &instr.op else {
        return None;
    };
    if !copy.src.is_unmodified() {
        return None;
    }
    let Dst::SSA(dst_vec) = &copy.dst else {
        return None;
    };
    if dst_vec.comps() != 1 {
        return None;
    }
    let dst = dst_vec[0];
    if !matches!(dst.file(), RegFile::GPR | RegFile::UGPR)
        || ineligible.contains(&dst)
    {
        return None;
    }

    let src_key = match &copy.src.src_ref {
        SrcRef::Zero => CopySrcKey::Zero,
        SrcRef::Imm32(v) => CopySrcKey::Imm32(*v),
        SrcRef::CBuf(CBufRef {
            buf: CBuf::Binding(idx),
            offset,
        }) => CopySrcKey::CBufBinding(*idx, *offset),
        SrcRef::CBuf(CBufRef {
            buf: CBuf::BindlessSSA(handle),
            offset,
        }) => CopySrcKey::CBufBindless(*handle, *offset),
        SrcRef::SSA(vec)
            if vec.comps() == 1
                && matches!(vec[0].file(), RegFile::GPR | RegFile::UGPR) =>
        {
            CopySrcKey::SSA(vec[0])
        }
        _ => return None,
    };

    Some((dst, src_key))
}

fn unpin_can_precede_block(
    cfg: &compiler::cfg::CFG<BasicBlock>,
    unpin_bi: usize,
    pre_bi: usize,
    stop_bi_0: usize,
    stop_bi_1: usize,
) -> bool {
    if unpin_bi == pre_bi || cfg.dominates(unpin_bi, pre_bi) {
        return true;
    }

    let mut stack = Vec::new();
    let mut visited: FxHashSet<usize> = Default::default();
    visited.insert(pre_bi);
    if pre_bi != stop_bi_0 && pre_bi != stop_bi_1 {
        stack.extend_from_slice(cfg.pred_indices(pre_bi));
    }

    while let Some(cur) = stack.pop() {
        if cur == unpin_bi {
            return true;
        }
        if !visited.insert(cur) {
            continue;
        }
        if cur != stop_bi_0 && cur != stop_bi_1 {
            stack.extend_from_slice(cfg.pred_indices(cur));
        }
    }

    false
}

fn find_hoist_preheader(
    cfg: &compiler::cfg::CFG<BasicBlock>,
    analysis: &CopyAnalysis,
    bi: usize,
    dst_file: RegFile,
    src_key: CopySrcKey,
) -> Option<usize> {
    let mut cur = bi;
    let mut best_pre = None;

    while let Some(h) = cfg.loop_header_index(cur) {
        let mut outside_pred = None;
        let mut single_outside_pred = true;
        for &p in cfg.pred_indices(h) {
            if !cfg.dominates(h, p) {
                if outside_pred.is_some() {
                    single_outside_pred = false;
                    break;
                }
                outside_pred = Some(p);
            }
        }
        let Some(pre_bi) = outside_pred.filter(|_| single_outside_pred) else {
            break;
        };
        if !cfg.dominates(pre_bi, h) {
            break;
        }

        let file_ok = dst_file != RegFile::UGPR || cfg[pre_bi].uniform;
        let src_ok = match src_key {
            CopySrcKey::Zero | CopySrcKey::Imm32(_) => true,
            CopySrcKey::SSA(ssa) => analysis
                .def_block
                .get(&ssa)
                .is_some_and(|&d_bi| cfg.dominates(d_bi, pre_bi)),
            CopySrcKey::CBufBinding(idx, _) => {
                cfg.succ_indices(pre_bi) == [h] && (bi == h || idx == 0)
            }
            CopySrcKey::CBufBindless(handle, _) => {
                if cfg.succ_indices(pre_bi) != [h] || bi != h {
                    false
                } else if let (Some(&d0), Some(&d1)) = (
                    analysis.def_block.get(&handle[0]),
                    analysis.def_block.get(&handle[1]),
                ) {
                    let defs_dom =
                        cfg.dominates(d0, pre_bi) && cfg.dominates(d1, pre_bi);
                    let pin_ok = match analysis.pin_block.get(&handle) {
                        Some(&p_bi) => cfg.dominates(p_bi, pre_bi),
                        None => cfg[pre_bi].uniform,
                    };
                    let not_unpinned = handle.iter().all(|ssa| {
                        analysis.unpin_blocks.get(ssa).is_none_or(|blocks| {
                            blocks.iter().all(|&u_bi| {
                                !unpin_can_precede_block(
                                    cfg, u_bi, pre_bi, d0, d1,
                                )
                            })
                        })
                    });
                    defs_dom && pin_ok && not_unpinned
                } else {
                    false
                }
            }
        };

        if file_ok && src_ok {
            best_pre = Some(pre_bi);
        } else {
            break;
        }

        // `loop_header_index(h)` returns `Some(h)`, so skip to its dominator
        // to walk enclosing outer loops.
        let Some(dom) = cfg.dom_parent_index(h) else {
            break;
        };
        cur = dom;
    }

    best_pre
}

fn take_budget(
    dst_file: RegFile,
    gpr_budget: &mut i32,
    ugpr_budget: &mut i32,
) -> bool {
    let budget = match dst_file {
        RegFile::GPR => gpr_budget,
        RegFile::UGPR => ugpr_budget,
        _ => return false,
    };
    if *budget > 0 {
        *budget -= 1;
        true
    } else {
        false
    }
}

fn apply_remap(f: &mut Function, remap: &FxHashMap<SSAValue, SSAValue>) {
    if remap.is_empty() {
        return;
    }

    for b in f.blocks.iter_mut() {
        for instr in &mut b.instrs {
            if op_forbids_copy_rewrite(&instr.op) {
                continue;
            }
            for src in instr.srcs_mut() {
                if let SrcRef::SSA(vec) = &mut src.src_ref {
                    if vec.comps() == 1 {
                        if let Some(&new_ssa) = remap.get(&vec[0]) {
                            debug_assert_eq!(vec[0].file(), new_ssa.file());
                            vec[0] = new_ssa;
                        }
                    }
                }
            }
        }
    }
}

fn insert_before_terminator(block: &mut BasicBlock, instr: Instr) {
    let mut insert_ip = block.instrs.len();
    while insert_ip > 0 {
        let prev = &block.instrs[insert_ip - 1];
        if matches!(prev.op, Op::PhiSrcs(_)) || prev.op.is_branch() {
            insert_ip -= 1;
        } else {
            break;
        }
    }
    block.instrs.insert(insert_ip, instr);
}

impl Function {
    pub fn opt_copy_cse(
        &mut self,
        sm: &ShaderModelInfo,
        max_regs: PerRegFile<i32>,
        shared_mem: u32,
        block_size: u32,
    ) {
        let live = SimpleLiveness::for_function(self);
        let baseline_max_live = live.calc_max_live(self);

        let reserved_gprs = SW_RESERVED_GPRS + (sm.hw_reserved_gprs() as i32);
        let baseline_gpr = max(baseline_max_live[RegFile::GPR] as i32, 1);
        let cliff_gprs = next_occupancy_cliff_with_reserved(
            sm,
            baseline_gpr,
            reserved_gprs,
            shared_mem,
            block_size,
        )
        .min(max_regs[RegFile::GPR]);

        let mut gpr_budget = (cliff_gprs
            - GPR_MARGIN
            - (baseline_max_live[RegFile::GPR] as i32))
            .max(0);
        let mut ugpr_budget = (max_regs[RegFile::UGPR]
            - UGPR_MARGIN
            - (baseline_max_live[RegFile::UGPR] as i32))
            .max(0);

        if gpr_budget == 0 && ugpr_budget == 0 {
            return;
        }

        let analysis = collect_copy_analysis(self);

        // Phase 1: Loop-invariant OpCopy hoisting (LICM)
        let mut hoist_groups: FxHashMap<
            (usize, RegFile, CopySrcKey),
            (u64, Vec<SSAValue>),
        > = Default::default();

        for (bi, b) in self.blocks.iter().enumerate() {
            if self.blocks.loop_depth(bi) == 0 {
                continue;
            }
            let block_weight = estimate_block_weight(&self.blocks, bi);
            for instr in &b.instrs {
                let Some((dst, src_key)) =
                    extract_eligible_copy(instr, &analysis.ineligible)
                else {
                    continue;
                };
                let dst_file = dst.file();
                let Some(pre_bi) = find_hoist_preheader(
                    &self.blocks,
                    &analysis,
                    bi,
                    dst_file,
                    src_key,
                ) else {
                    continue;
                };
                let entry = hoist_groups
                    .entry((pre_bi, dst_file, src_key))
                    .or_default();
                entry.0 = entry.0.saturating_add(block_weight);
                entry.1.push(dst);
            }
        }

        let mut sorted_hoists: Vec<_> = hoist_groups.into_iter().collect();
        sorted_hoists.sort_by_key(
            |&((pre_bi, dst_file, src_key), (score, _))| {
                (
                    Reverse(score),
                    pre_bi,
                    u8::from(dst_file),
                    src_key.sort_key(),
                )
            },
        );

        let mut remap1: FxHashMap<SSAValue, SSAValue> = Default::default();
        for ((pre_bi, dst_file, src_key), (_score, old_dsts)) in sorted_hoists {
            if !take_budget(dst_file, &mut gpr_budget, &mut ugpr_budget) {
                continue;
            }
            let hoisted = self.ssa_alloc.alloc(dst_file);
            let copy_instr = Instr::new(OpCopy {
                dst: hoisted.into(),
                src: src_key.into_src(),
            });
            insert_before_terminator(&mut self.blocks[pre_bi], copy_instr);
            for old_dst in old_dsts {
                remap1.insert(old_dst, hoisted);
            }
        }

        apply_remap(self, &remap1);

        // Phase 2: Intra-block OpCopy deduplication (CSE)
        let mut remap2: FxHashMap<SSAValue, SSAValue> = Default::default();
        for bi in 0..self.blocks.len() {
            let block_weight = estimate_block_weight(&self.blocks, bi);
            let mut groups: FxHashMap<
                (RegFile, CopySrcKey),
                Vec<(usize, SSAValue)>,
            > = Default::default();

            for (ip, instr) in self.blocks[bi].instrs.iter().enumerate() {
                let Some((dst, src_key)) =
                    extract_eligible_copy(instr, &analysis.ineligible)
                else {
                    continue;
                };
                if remap1.contains_key(&dst) {
                    continue;
                }
                groups
                    .entry((dst.file(), src_key))
                    .or_default()
                    .push((ip, dst));
            }

            let mut dup_groups: Vec<_> = groups
                .into_iter()
                .filter(|(_, entries)| entries.len() >= 2)
                .collect();
            dup_groups.sort_by_key(|&((dst_file, src_key), ref entries)| {
                let savings =
                    ((entries.len() - 1) as u64).saturating_mul(block_weight);
                (
                    Reverse(savings),
                    entries[0].0,
                    u8::from(dst_file),
                    src_key.sort_key(),
                )
            });

            for ((dst_file, _src_key), entries) in dup_groups {
                if !take_budget(dst_file, &mut gpr_budget, &mut ugpr_budget) {
                    continue;
                }
                let canonical = entries[0].1;
                for &(_ip, dup_dst) in &entries[1..] {
                    remap2.insert(dup_dst, canonical);
                }
            }
        }

        apply_remap(self, &remap2);
    }
}

impl Shader<'_> {
    /// Post-`legalize` pressure-bounded LICM and intra-block CSE for `OpCopy`.
    ///
    /// `legalize` emits fresh `OpCopy` instructions from immediates, constant
    /// buffers, and uniform registers whenever an ALU instruction has multiple
    /// non-GPR sources. Hoisting loop-invariant copies to a dominating
    /// preheader and deduplicating identical copies within a block removes
    /// redundant `MOV` / `LDC` instructions without crossing an occupancy cliff.
    pub fn opt_copy_cse(&mut self) {
        let mut max_regs = PerRegFile::<i32>::new_with(|f| {
            self.sm.num_regs(f).try_into().unwrap()
        });
        if let ShaderStageInfo::Compute(cs_info) = &self.info.stage {
            max_regs[RegFile::GPR] = min(
                max_regs[RegFile::GPR],
                (gpr_limit_from_local_size(&cs_info.local_size)
                    - self.sm.hw_reserved_gprs())
                .try_into()
                .unwrap(),
            );
        }
        max_regs[RegFile::GPR] -= SW_RESERVED_GPRS;

        let (shared_mem, block_size) = self.info.stage.occupancy_params();
        for f in &mut self.functions {
            f.opt_copy_cse(self.sm, max_regs, shared_mem, block_size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compiler::cfg::CFGBuilder;
    use rustc_hash::FxBuildHasher;

    fn make_single_block_func(
        ssa_alloc: SSAValueAllocator,
        instrs: Vec<Instr>,
    ) -> Function {
        let mut labels = LabelAllocator::new();
        let mut cfg = CFGBuilder::<usize, BasicBlock, FxBuildHasher>::new();
        cfg.add_node(
            0usize,
            BasicBlock {
                label: labels.alloc(),
                uniform: true,
                instrs,
            },
        );
        Function {
            ssa_alloc,
            phi_alloc: PhiAllocator::new(),
            blocks: cfg.as_cfg(true),
        }
    }

    fn max_regs_sm120(sm: &ShaderModelInfo) -> PerRegFile<i32> {
        let mut max_regs =
            PerRegFile::<i32>::new_with(|f| sm.num_regs(f).try_into().unwrap());
        max_regs[RegFile::GPR] -= SW_RESERVED_GPRS;
        max_regs
    }

    #[test]
    fn dedups_intrablock_imm_copies() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let mut alloc = SSAValueAllocator::new();
        let a = alloc.alloc(RegFile::GPR);
        let c1 = alloc.alloc(RegFile::GPR);
        let c2 = alloc.alloc(RegFile::GPR);
        let d1 = alloc.alloc(RegFile::GPR);
        let d2 = alloc.alloc(RegFile::GPR);

        let instrs = vec![
            Instr::new(OpCopy {
                dst: c1.into(),
                src: 0x3f800000u32.into(),
            }),
            Instr::new(OpFFma {
                dst: d1.into(),
                srcs: [a.into(), 0x40000000u32.into(), c1.into()],
                saturate: false,
                rnd_mode: FRndMode::NearestEven,
                ftz: true,
                dnz: false,
            }),
            Instr::new(OpCopy {
                dst: c2.into(),
                src: 0x3f800000u32.into(),
            }),
            Instr::new(OpFFma {
                dst: d2.into(),
                srcs: [d1.into(), 0x40000000u32.into(), c2.into()],
                saturate: false,
                rnd_mode: FRndMode::NearestEven,
                ftz: true,
                dnz: false,
            }),
        ];

        let mut f = make_single_block_func(alloc, instrs);
        f.opt_copy_cse(&sm, max_regs_sm120(&sm), 0, 256);

        let Op::FFma(ffma1) = &f.blocks[0].instrs[1].op else {
            panic!("Expected FFma");
        };
        let Op::FFma(ffma2) = &f.blocks[0].instrs[3].op else {
            panic!("Expected FFma");
        };
        assert_eq!(ffma1.srcs[2].as_ssa().unwrap()[0], c1);
        assert_eq!(ffma2.srcs[2].as_ssa().unwrap()[0], c1);
    }

    #[test]
    fn skips_copies_feeding_vector_sources() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let mut alloc = SSAValueAllocator::new();
        let c1 = alloc.alloc(RegFile::GPR);
        let c2 = alloc.alloc(RegFile::GPR);
        let addr = alloc.alloc_vec(RegFile::GPR, 2);

        let instrs = vec![
            Instr::new(OpCopy {
                dst: c1.into(),
                src: 0x12345678u32.into(),
            }),
            Instr::new(OpCopy {
                dst: c2.into(),
                src: 0x12345678u32.into(),
            }),
            Instr::new(OpSt {
                addr: SSARef::new(&[c1, c2]).into(),
                uniform_addr: Src::ZERO,
                data: addr.into(),
                offset: 0,
                stride: OffsetStride::X1,
                access: MemAccess {
                    mem_type: MemType::B64,
                    space: MemSpace::Global(MemAddrType::A64),
                    order: MemOrder::Strong(MemScope::GPU),
                    eviction_priority: MemEvictionPriority::Normal,
                },
            }),
        ];

        let mut f = make_single_block_func(alloc, instrs);
        f.opt_copy_cse(&sm, max_regs_sm120(&sm), 0, 256);

        let Op::St(st) = &f.blocks[0].instrs[2].op else {
            panic!("Expected St");
        };
        let vec = st.addr.as_ssa().unwrap();
        assert_eq!(vec[0], c1);
        assert_eq!(vec[1], c2);
    }

    #[test]
    fn dedups_intrablock_bindless_cbuf_copies() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let mut alloc = SSAValueAllocator::new();
        let h0 = alloc.alloc(RegFile::UGPR);
        let h1 = alloc.alloc(RegFile::UGPR);
        let handle = [h0, h1];
        let a = alloc.alloc(RegFile::GPR);
        let c1 = alloc.alloc(RegFile::GPR);
        let c2 = alloc.alloc(RegFile::GPR);
        let d1 = alloc.alloc(RegFile::GPR);
        let d2 = alloc.alloc(RegFile::GPR);

        let cb_src: Src = SrcRef::CBuf(CBufRef {
            buf: CBuf::BindlessSSA(handle),
            offset: 0x20,
        })
        .into();

        let instrs = vec![
            Instr::new(OpCopy {
                dst: h0.into(),
                src: SrcRef::CBuf(CBufRef {
                    buf: CBuf::Binding(0),
                    offset: 0x10,
                })
                .into(),
            }),
            Instr::new(OpCopy {
                dst: h1.into(),
                src: SrcRef::CBuf(CBufRef {
                    buf: CBuf::Binding(0),
                    offset: 0x14,
                })
                .into(),
            }),
            Instr::new(OpCopy {
                dst: c1.into(),
                src: cb_src.clone(),
            }),
            Instr::new(OpFFma {
                dst: d1.into(),
                srcs: [a.into(), 0x40000000u32.into(), c1.into()],
                saturate: false,
                rnd_mode: FRndMode::NearestEven,
                ftz: true,
                dnz: false,
            }),
            Instr::new(OpCopy {
                dst: c2.into(),
                src: cb_src,
            }),
            Instr::new(OpFFma {
                dst: d2.into(),
                srcs: [d1.into(), 0x40000000u32.into(), c2.into()],
                saturate: false,
                rnd_mode: FRndMode::NearestEven,
                ftz: true,
                dnz: false,
            }),
        ];

        let mut f = make_single_block_func(alloc, instrs);
        f.opt_copy_cse(&sm, max_regs_sm120(&sm), 0, 256);

        let Op::FFma(ffma1) = &f.blocks[0].instrs[3].op else {
            panic!("Expected FFma");
        };
        let Op::FFma(ffma2) = &f.blocks[0].instrs[5].op else {
            panic!("Expected FFma");
        };
        assert_eq!(ffma1.srcs[2].as_ssa().unwrap()[0], c1);
        assert_eq!(ffma2.srcs[2].as_ssa().unwrap()[0], c1);
    }

    #[test]
    fn hoists_bindless_cbuf_copy_after_pin_in_preheader() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let mut alloc = SSAValueAllocator::new();
        let h_orig = alloc.alloc_vec(RegFile::UGPR, 2);
        let h_pin = alloc.alloc_vec(RegFile::UGPR, 2);
        let h_unpin = alloc.alloc_vec(RegFile::UGPR, 2);
        let a = alloc.alloc(RegFile::GPR);
        let c1 = alloc.alloc(RegFile::GPR);
        let d1 = alloc.alloc(RegFile::GPR);
        let cond = alloc.alloc(RegFile::Pred);

        let mut labels = LabelAllocator::new();
        let lbl_pre = labels.alloc();
        let lbl_loop = labels.alloc();
        let lbl_exit = labels.alloc();

        let cb_src: Src = SrcRef::CBuf(CBufRef {
            buf: CBuf::BindlessSSA([h_pin[0], h_pin[1]]),
            offset: 0x40,
        })
        .into();

        let mut cfg = CFGBuilder::<usize, BasicBlock, rustc_hash::FxBuildHasher>::new();
        cfg.add_node(
            0,
            BasicBlock {
                label: lbl_pre,
                uniform: true,
                instrs: vec![
                    Instr::new(OpCopy {
                        dst: h_orig[0].into(),
                        src: 0x100u32.into(),
                    }),
                    Instr::new(OpCopy {
                        dst: h_orig[1].into(),
                        src: 0x200u32.into(),
                    }),
                    Instr::new(OpPin {
                        dst: h_pin.clone().into(),
                        src: h_orig.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            1,
            BasicBlock {
                label: lbl_loop,
                uniform: false,
                instrs: vec![
                    Instr::new(OpCopy {
                        dst: c1.into(),
                        src: cb_src,
                    }),
                    Instr::new(OpFFma {
                        dst: d1.into(),
                        srcs: [a.into(), 0x40000000u32.into(), c1.into()],
                        saturate: false,
                        rnd_mode: FRndMode::NearestEven,
                        ftz: true,
                        dnz: false,
                    }),
                    Instr::new(OpBra {
                        target: lbl_loop,
                        cond: cond.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            2,
            BasicBlock {
                label: lbl_exit,
                uniform: true,
                instrs: vec![Instr::new(OpUnpin {
                    dst: h_unpin.into(),
                    src: h_pin.into(),
                })],
            },
        );
        cfg.add_edge(0, 1);
        cfg.add_edge(1, 1);
        cfg.add_edge(1, 2);

        let mut f = Function {
            ssa_alloc: alloc,
            phi_alloc: PhiAllocator::new(),
            blocks: cfg.as_cfg(true),
        };
        f.opt_copy_cse(&sm, max_regs_sm120(&sm), 0, 256);

        // Hoisted OpCopy must be inserted in preheader AFTER OpPin.
        assert_eq!(f.blocks[0].instrs.len(), 4);
        assert!(matches!(f.blocks[0].instrs[2].op, Op::Pin(_)));
        let Op::Copy(hoisted_copy) = &f.blocks[0].instrs[3].op else {
            panic!("Expected hoisted OpCopy after OpPin in preheader");
        };
        let hoisted_ssa = hoisted_copy.dst.as_ssa().unwrap()[0];

        let Op::FFma(ffma) = &f.blocks[1].instrs[1].op else {
            panic!("Expected FFma in loop header");
        };
        assert_eq!(ffma.srcs[2].as_ssa().unwrap()[0], hoisted_ssa);
    }

    #[test]
    fn does_not_hoist_bindless_cbuf_copy_above_pin_or_after_unpin() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);

        // Case 1: OpPin is inside the loop header, so the copy must NOT hoist
        // above OpPin into the preheader.
        {
            let mut alloc = SSAValueAllocator::new();
            let h_orig = alloc.alloc_vec(RegFile::UGPR, 2);
            let h_pin = alloc.alloc_vec(RegFile::UGPR, 2);
            let a = alloc.alloc(RegFile::GPR);
            let c1 = alloc.alloc(RegFile::GPR);
            let d1 = alloc.alloc(RegFile::GPR);
            let cond = alloc.alloc(RegFile::Pred);

            let mut labels = LabelAllocator::new();
            let lbl_pre = labels.alloc();
            let lbl_loop = labels.alloc();
            let lbl_exit = labels.alloc();

            let cb_src: Src = SrcRef::CBuf(CBufRef {
                buf: CBuf::BindlessSSA([h_pin[0], h_pin[1]]),
                offset: 0x40,
            })
            .into();

            let mut cfg = CFGBuilder::<usize, BasicBlock, rustc_hash::FxBuildHasher>::new();
            cfg.add_node(
                0,
                BasicBlock {
                    label: lbl_pre,
                    uniform: true,
                    instrs: vec![
                        Instr::new(OpCopy {
                            dst: h_orig[0].into(),
                            src: 0x100u32.into(),
                        }),
                        Instr::new(OpCopy {
                            dst: h_orig[1].into(),
                            src: 0x200u32.into(),
                        }),
                    ],
                },
            );
            cfg.add_node(
                1,
                BasicBlock {
                    label: lbl_loop,
                    uniform: true,
                    instrs: vec![
                        Instr::new(OpPin {
                            dst: h_pin.into(),
                            src: h_orig.into(),
                        }),
                        Instr::new(OpCopy {
                            dst: c1.into(),
                            src: cb_src,
                        }),
                        Instr::new(OpFFma {
                            dst: d1.into(),
                            srcs: [a.into(), 0x40000000u32.into(), c1.into()],
                            saturate: false,
                            rnd_mode: FRndMode::NearestEven,
                            ftz: true,
                            dnz: false,
                        }),
                        Instr::new(OpBra {
                            target: lbl_loop,
                            cond: cond.into(),
                        }),
                    ],
                },
            );
            cfg.add_node(
                2,
                BasicBlock {
                    label: lbl_exit,
                    uniform: true,
                    instrs: vec![],
                },
            );
            cfg.add_edge(0, 1);
            cfg.add_edge(1, 1);
            cfg.add_edge(1, 2);

            let mut f = Function {
                ssa_alloc: alloc,
                phi_alloc: PhiAllocator::new(),
                blocks: cfg.as_cfg(true),
            };
            f.opt_copy_cse(&sm, max_regs_sm120(&sm), 0, 256);

            assert_eq!(f.blocks[0].instrs.len(), 2);
            let Op::FFma(ffma) = &f.blocks[1].instrs[2].op else {
                panic!("Expected FFma in loop header");
            };
            assert_eq!(ffma.srcs[2].as_ssa().unwrap()[0], c1);
        }

        // Case 2: OpUnpin executes in the preheader, so hoisting to the end of
        // the preheader would place the copy below OpUnpin and must be skipped.
        {
            let mut alloc = SSAValueAllocator::new();
            let h_orig = alloc.alloc_vec(RegFile::UGPR, 2);
            let h_pin = alloc.alloc_vec(RegFile::UGPR, 2);
            let h_unpin = alloc.alloc_vec(RegFile::UGPR, 2);
            let a = alloc.alloc(RegFile::GPR);
            let c1 = alloc.alloc(RegFile::GPR);
            let d1 = alloc.alloc(RegFile::GPR);
            let cond = alloc.alloc(RegFile::Pred);

            let mut labels = LabelAllocator::new();
            let lbl_pre = labels.alloc();
            let lbl_loop = labels.alloc();
            let lbl_exit = labels.alloc();

            let cb_src: Src = SrcRef::CBuf(CBufRef {
                buf: CBuf::BindlessSSA([h_pin[0], h_pin[1]]),
                offset: 0x40,
            })
            .into();

            let mut cfg = CFGBuilder::<usize, BasicBlock, rustc_hash::FxBuildHasher>::new();
            cfg.add_node(
                0,
                BasicBlock {
                    label: lbl_pre,
                    uniform: true,
                    instrs: vec![
                        Instr::new(OpCopy {
                            dst: h_orig[0].into(),
                            src: 0x100u32.into(),
                        }),
                        Instr::new(OpCopy {
                            dst: h_orig[1].into(),
                            src: 0x200u32.into(),
                        }),
                        Instr::new(OpPin {
                            dst: h_pin.clone().into(),
                            src: h_orig.into(),
                        }),
                        Instr::new(OpUnpin {
                            dst: h_unpin.into(),
                            src: h_pin.into(),
                        }),
                    ],
                },
            );
            cfg.add_node(
                1,
                BasicBlock {
                    label: lbl_loop,
                    uniform: false,
                    instrs: vec![
                        Instr::new(OpCopy {
                            dst: c1.into(),
                            src: cb_src,
                        }),
                        Instr::new(OpFFma {
                            dst: d1.into(),
                            srcs: [a.into(), 0x40000000u32.into(), c1.into()],
                            saturate: false,
                            rnd_mode: FRndMode::NearestEven,
                            ftz: true,
                            dnz: false,
                        }),
                        Instr::new(OpBra {
                            target: lbl_loop,
                            cond: cond.into(),
                        }),
                    ],
                },
            );
            cfg.add_node(
                2,
                BasicBlock {
                    label: lbl_exit,
                    uniform: true,
                    instrs: vec![],
                },
            );
            cfg.add_edge(0, 1);
            cfg.add_edge(1, 1);
            cfg.add_edge(1, 2);

            let mut f = Function {
                ssa_alloc: alloc,
                phi_alloc: PhiAllocator::new(),
                blocks: cfg.as_cfg(true),
            };
            f.opt_copy_cse(&sm, max_regs_sm120(&sm), 0, 256);

            assert_eq!(f.blocks[0].instrs.len(), 4);
            let Op::FFma(ffma) = &f.blocks[1].instrs[1].op else {
                panic!("Expected FFma in loop header");
            };
            assert_eq!(ffma.srcs[2].as_ssa().unwrap()[0], c1);
        }
    }
}
