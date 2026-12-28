// Copyright © 2024 Collabora, Ltd.
// SPDX-License-Identifier: MIT

use crate::ir::*;

use rustc_hash::FxHashMap;
use std::sync::OnceLock;

fn nak_opt_ur_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var_os("NAK_NO_OPT_UR").is_none_or(|v| v != "1")
    })
}

fn should_lower_to_warp(
    sm: &ShaderModelInfo,
    instr: &Instr,
    r2ur: &FxHashMap<SSAValue, SSAValue>,
    warp_to_ur: &FxHashMap<SSAValue, SSAValue>,
    opt_ur: bool,
) -> bool {
    if matches!(instr.op, Op::Ldcg(_)) {
        return false;
    }

    if !sm.op_can_be_uniform(&instr.op) {
        return true;
    }

    if !opt_ur {
        let mut num_non_uniform_srcs = 0;
        instr.for_each_ssa_use(|ssa| {
            if !ssa.is_uniform() || r2ur.contains_key(ssa) {
                num_non_uniform_srcs += 1;
            }
        });
        return num_non_uniform_srcs >= 2;
    }

    let mut seen: Vec<SSAValue> = Vec::new();
    let mut num_non_uniform_srcs = 0usize;
    for src in instr.srcs() {
        if let SrcRef::CBuf(CBufRef {
            buf: CBuf::BindlessSSA(h),
            ..
        }) = &src.src_ref
        {
            // Keep legalize.rs's pinned invariant intact for BindlessSSA handles:
            // never substitute unpinned OpR2URs into a bindless cbuf handle.
            if !h[0].is_uniform()
                || !h[1].is_uniform()
                || r2ur.contains_key(&h[0])
                || r2ur.contains_key(&h[1])
            {
                return true;
            }
        }
    }
    instr.for_each_ssa_use(|ssa| {
        if seen.contains(ssa) {
            return;
        }
        seen.push(*ssa);
        if r2ur.contains_key(ssa)
            || (!ssa.is_uniform() && !warp_to_ur.contains_key(ssa))
        {
            num_non_uniform_srcs += 1;
        }
    });

    let mut num_dst_ssas = 0usize;
    instr.for_each_ssa_def(|_| num_dst_ssas += 1);

    num_non_uniform_srcs > num_dst_ssas.max(1)
}

fn propagate_r2ur(
    instr: &mut Instr,
    r2ur: &FxHashMap<SSAValue, SSAValue>,
) -> bool {
    let mut progress = false;

    // We don't want Instr::for_each_ssa_use_mut() because it would treat
    // bindless cbuf sources as SSA sources.
    for src in instr.srcs_mut() {
        if let SrcRef::SSA(vec) = &mut src.src_ref {
            for ssa in &mut vec[..] {
                if let Some(r) = r2ur.get(ssa) {
                    progress = true;
                    *ssa = *r;
                }
            }
        }
    }

    progress
}

impl Shader<'_> {
    pub fn opt_uniform_instrs(&mut self) {
        let sm = self.sm;
        let opt_ur = nak_opt_ur_enabled();
        let mut r2ur = Default::default();
        let mut propagated_r2ur = false;
        for f in &mut self.functions {
            let alloc = &mut f.ssa_alloc;
            for b in &mut f.blocks {
                let mut warp_to_ur: FxHashMap<SSAValue, SSAValue> =
                    Default::default();
                b.map_instrs(|mut instr| match &instr.op {
                    Op::Redux(_)
                    | Op::PhiDsts(_)
                    | Op::PhiSrcs(_)
                    | Op::Pin(_)
                    | Op::Unpin(_)
                    | Op::Vote(_) => [instr].into(),
                    Op::Kill(_) => {
                        warp_to_ur.clear();
                        [instr].into()
                    }
                    Op::Bra(bra) if sm.sm() >= 80 => {
                        match &instr.pred.pred_ref {
                            PredRef::SSA(ssa)
                                if ssa.file() == RegFile::UPred =>
                            {
                                let bra_u = OpBra {
                                    target: bra.target,
                                    cond: instr.pred.into(),
                                };
                                [Instr::new(bra_u)].into()
                            }
                            _ => [instr].into(),
                        }
                    }
                    _ if instr.is_uniform() => {
                        let mut b = InstrBuilder::new(sm);
                        if should_lower_to_warp(
                            sm,
                            &instr,
                            &r2ur,
                            &warp_to_ur,
                            opt_ur,
                        ) {
                            propagated_r2ur |=
                                propagate_r2ur(&mut instr, &r2ur);
                            instr.for_each_ssa_def_mut(|ssa| {
                                let w = alloc.alloc(ssa.file().to_warp());
                                r2ur.insert(*ssa, w);
                                b.push_op(OpR2UR {
                                    dst: (*ssa).into(),
                                    src: w.into(),
                                });
                                *ssa = w;
                            });
                            let mut v = b.into_vec();
                            v.insert(0, instr);
                            v.into()
                        } else {
                            // We may have non-uniform sources
                            instr.for_each_ssa_use_mut(|ssa| {
                                let file = ssa.file();
                                if !file.is_uniform() {
                                    match file {
                                        RegFile::GPR => {
                                            let u = if opt_ur {
                                                if let Some(&cached) =
                                                    warp_to_ur.get(ssa)
                                                {
                                                    cached
                                                } else {
                                                    let u = alloc.alloc(
                                                        file.to_uniform()
                                                            .unwrap(),
                                                    );
                                                    b.push_op(OpR2UR {
                                                        dst: u.into(),
                                                        src: (*ssa).into(),
                                                    });
                                                    warp_to_ur.insert(*ssa, u);
                                                    u
                                                }
                                            } else {
                                                let u = alloc.alloc(
                                                    file.to_uniform().unwrap(),
                                                );
                                                b.push_op(OpR2UR {
                                                    dst: u.into(),
                                                    src: (*ssa).into(),
                                                });
                                                u
                                            };
                                            *ssa = u;
                                        }
                                        RegFile::Pred => {
                                            let u = alloc.alloc(
                                                file.to_uniform().unwrap(),
                                            );
                                            b.push_op(OpVote {
                                                op: VoteOp::Any,
                                                ballot: Dst::None,
                                                vote: u.into(),
                                                pred: (*ssa).into(),
                                            });
                                            *ssa = u;
                                        }
                                        _ => panic!(
                                            "Unsupported non-uniform source file {file:?}"
                                        ),
                                    }
                                }
                            });
                            b.push_instr(instr);
                            b.into_mapped_instrs()
                        }
                    }
                    _ => {
                        propagated_r2ur |= propagate_r2ur(&mut instr, &r2ur);
                        [instr].into()
                    }
                });
            }
        }

        if propagated_r2ur {
            self.opt_dce();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compiler::cfg::CFGBuilder;
    use rustc_hash::FxBuildHasher;

    #[test]
    fn test_opt_uniform_memoize_r2ur_and_wide_ldcu() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let mut ssa_alloc = SSAValueAllocator::new();
        let w0 = ssa_alloc.alloc(RegFile::GPR);
        let u_dst0 = ssa_alloc.alloc(RegFile::UGPR);
        let u_dst1 = ssa_alloc.alloc(RegFile::UGPR);
        let h0 = ssa_alloc.alloc(RegFile::GPR);
        let h1 = ssa_alloc.alloc(RegFile::GPR);
        let u_h0 = ssa_alloc.alloc(RegFile::UGPR);
        let u_h1 = ssa_alloc.alloc(RegFile::UGPR);
        let u_ldc_dst = ssa_alloc.alloc_vec(RegFile::UGPR, 4);

        let mut label_alloc = LabelAllocator::new();
        let instrs = vec![
            Instr::new(OpIAdd3 {
                dst: u_dst0.into(),
                overflow: [Dst::None, Dst::None],
                srcs: [w0.into(), SrcRef::Imm32(1).into(), SrcRef::Zero.into()],
            }),
            Instr::new(OpIAdd3 {
                dst: u_dst1.into(),
                overflow: [Dst::None, Dst::None],
                srcs: [w0.into(), SrcRef::Imm32(2).into(), SrcRef::Zero.into()],
            }),
            Instr::new(OpLdc {
                dst: u_ldc_dst.into(),
                cb: CBufRef {
                    buf: CBuf::BindlessSSA([u_h0, u_h1]),
                    offset: 0,
                }
                .into(),
                offset: w0.into(),
                mode: LdcMode::Indexed,
                mem_type: MemType::B128,
            }),
            Instr::new(OpLdc {
                dst: ssa_alloc.alloc_vec(RegFile::UGPR, 4).into(),
                cb: CBufRef {
                    buf: CBuf::BindlessSSA([h0, h1]),
                    offset: 0,
                }
                .into(),
                offset: SrcRef::Zero.into(),
                mode: LdcMode::Indexed,
                mem_type: MemType::B128,
            }),
        ];

        let mut cfg = CFGBuilder::<u32, BasicBlock, FxBuildHasher>::new();
        cfg.add_node(
            0,
            BasicBlock {
                label: label_alloc.alloc(),
                uniform: true,
                instrs,
            },
        );
        let f = Function {
            ssa_alloc,
            phi_alloc: PhiAllocator::new(),
            blocks: cfg.as_cfg(false),
        };
        let mut shader = Shader {
            sm: &sm,
            info: ShaderInfo {
                max_warps_per_sm: 0,
                num_gprs: 0,
                num_instrs: 0,
                num_static_cycles: 0,
                num_spills_to_mem: 0,
                num_fills_from_mem: 0,
                num_spills_to_reg: 0,
                num_fills_from_reg: 0,
                num_control_barriers: 0,
                slm_size: 0,
                max_crs_depth: 0,
                uses_global_mem: false,
                writes_global_mem: false,
                uses_fp64: false,
                uses_ttu: false,
                stage: ShaderStageInfo::Compute(ComputeShaderInfo {
                    local_size: [64, 1, 1],
                    smem_size: 0,
                }),
                io: ShaderIoInfo::None,
            },
            functions: vec![f],
        };

        shader.opt_uniform_instrs();
        let out = &shader.functions[0].blocks[0].instrs;
        let r2ur_w0_count = out
            .iter()
            .filter(|i| match &i.op {
                Op::R2UR(op) => {
                    op.src.src_ref.as_ssa().is_some_and(|s| s[..] == [w0])
                }
                _ => false,
            })
            .count();
        assert_eq!(r2ur_w0_count, 1, "expected shared R2UR for w0");

        let ldcs: Vec<_> = out
            .iter()
            .filter(|i| matches!(i.op, Op::Ldc(_)))
            .collect();
        assert_eq!(ldcs.len(), 2);
        assert!(
            ldcs[0].is_uniform(),
            "pinned uniform BindlessSSA LDCU.128 must stay uniform"
        );
        assert!(
            !ldcs[1].is_uniform(),
            "non-uniform BindlessSSA handle LDC must lower to warp"
        );
    }
}
