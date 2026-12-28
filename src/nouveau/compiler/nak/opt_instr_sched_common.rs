// Copyright © 2024 Valve Corporation
// SPDX-License-Identifier: MIT

use crate::ir::*;
use compiler::cfg::CFG;
use std::cmp::Reverse;
use std::cmp::max;

pub mod graph {
    #[derive(Clone)]
    pub struct Edge<EdgeLabel> {
        pub label: EdgeLabel,
        pub head_idx: usize,
    }

    #[derive(Clone)]
    pub struct Node<NodeLabel, EdgeLabel> {
        pub label: NodeLabel,
        pub outgoing_edges: Vec<Edge<EdgeLabel>>,
    }

    #[derive(Clone)]
    pub struct Graph<NodeLabel, EdgeLabel> {
        pub nodes: Vec<Node<NodeLabel, EdgeLabel>>,
    }

    impl<NodeLabel, EdgeLabel> Graph<NodeLabel, EdgeLabel> {
        pub fn new(node_labels: impl Iterator<Item = NodeLabel>) -> Self {
            let nodes = node_labels
                .map(|label| Node {
                    label,
                    outgoing_edges: Vec::new(),
                })
                .collect();

            Graph { nodes }
        }

        pub fn add_edge(
            &mut self,
            tail_idx: usize,
            head_idx: usize,
            label: EdgeLabel,
        ) {
            assert!(head_idx < self.nodes.len());
            self.nodes[tail_idx]
                .outgoing_edges
                .push(Edge { label, head_idx });
        }

        pub fn reverse(&mut self) {
            let old_edges: Vec<_> = self
                .nodes
                .iter_mut()
                .map(|node| std::mem::take(&mut node.outgoing_edges))
                .collect();

            for (tail_idx, edges) in old_edges.into_iter().enumerate() {
                for e in edges.into_iter() {
                    self.add_edge(e.head_idx, tail_idx, e.label);
                }
            }
        }
    }
}

use std::sync::OnceLock;

fn nak_mem_split_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var_os("NAK_NO_MEM_SPLIT").is_none_or(|v| v != "1")
    })
}

pub(crate) fn nak_old_var_lat() -> bool {
    static OLD: OnceLock<bool> = OnceLock::new();
    *OLD.get_or_init(|| {
        std::env::var_os("NAK_OLD_VAR_LAT").is_some_and(|v| v == "1")
    })
}

#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub enum MemDomain {
    Local,
    Shared,
    Global,
    Any,
}

impl MemDomain {
    #[allow(dead_code)]
    fn from_space(space: MemSpace) -> Self {
        match space {
            MemSpace::Local => MemDomain::Local,
            MemSpace::Shared => MemDomain::Shared,
            MemSpace::Global(_) => MemDomain::Global,
        }
    }

    fn indices(self) -> &'static [usize] {
        match self {
            MemDomain::Local => &[0],
            MemDomain::Shared => &[1],
            MemDomain::Global => &[2],
            MemDomain::Any => &[0, 1, 2],
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq, Debug)]
pub enum SideEffect {
    /// No side effect (ALU-like)
    None,

    /// Instruction reads memory in the given domain (may reorder with reads)
    MemRead(MemDomain),

    /// Instruction writes memory (or is strongly ordered / atomic)
    MemWrite(MemDomain),

    /// This instcuction is a full code motion barrier
    ///
    /// No other instruction will be re-ordered with respect to this one
    Barrier,
}

impl From<MemOrder> for SideEffect {
    fn from(order: MemOrder) -> Self {
        match order {
            MemOrder::Constant => SideEffect::None,
            MemOrder::Weak | MemOrder::Strong(_) => {
                SideEffect::MemWrite(MemDomain::Any)
            }
        }
    }
}

pub struct MemDepTracker {
    last_write: [Option<usize>; 3],
    reads_since_write: [Vec<usize>; 3],
}

impl MemDepTracker {
    pub fn new() -> Self {
        Self {
            last_write: [None; 3],
            reads_since_write: [Vec::new(), Vec::new(), Vec::new()],
        }
    }

    pub fn clear(&mut self) {
        self.last_write = [None; 3];
        for reads in &mut self.reads_since_write {
            reads.clear();
        }
    }

    pub fn add_forward(&mut self, g: &mut DepGraph, ip: usize, se: SideEffect) {
        match se {
            SideEffect::MemRead(domain) => {
                for &k in domain.indices() {
                    if let Some(w_ip) = self.last_write[k] {
                        g.add_edge(w_ip, ip, EdgeLabel { latency: 0 });
                    }
                    self.reads_since_write[k].push(ip);
                }
            }
            SideEffect::MemWrite(domain) => {
                for &k in domain.indices() {
                    if let Some(w_ip) = self.last_write[k] {
                        g.add_edge(w_ip, ip, EdgeLabel { latency: 0 });
                    }
                    for &r_ip in &self.reads_since_write[k] {
                        g.add_edge(r_ip, ip, EdgeLabel { latency: 0 });
                    }
                    self.reads_since_write[k].clear();
                    self.last_write[k] = Some(ip);
                }
            }
            SideEffect::None | SideEffect::Barrier => (),
        }
    }

    pub fn add_reverse(&mut self, g: &mut DepGraph, ip: usize, se: SideEffect) {
        match se {
            SideEffect::MemRead(domain) => {
                for &k in domain.indices() {
                    if let Some(w_ip) = self.last_write[k] {
                        g.add_edge(ip, w_ip, EdgeLabel { latency: 0 });
                    }
                    self.reads_since_write[k].push(ip);
                }
            }
            SideEffect::MemWrite(domain) => {
                for &k in domain.indices() {
                    if let Some(w_ip) = self.last_write[k] {
                        g.add_edge(ip, w_ip, EdgeLabel { latency: 0 });
                    }
                    for &r_ip in &self.reads_since_write[k] {
                        g.add_edge(ip, r_ip, EdgeLabel { latency: 0 });
                    }
                    self.reads_since_write[k].clear();
                    self.last_write[k] = Some(ip);
                }
            }
            SideEffect::None | SideEffect::Barrier => (),
        }
    }
}

pub fn side_effect_type(op: &Op) -> SideEffect {
    let split = nak_mem_split_enabled();
    match op {
        // Float ALU
        Op::F2FP(_)
        | Op::FAdd(_)
        | Op::FFma(_)
        | Op::FMnMx(_)
        | Op::FMul(_)
        | Op::FSet(_)
        | Op::FSetP(_)
        | Op::HAdd2(_)
        | Op::HFma2(_)
        | Op::HMul2(_)
        | Op::HSet2(_)
        | Op::HSetP2(_)
        | Op::HMnMx2(_)
        | Op::FSwz(_)
        | Op::FSwzAdd(_) => SideEffect::None,

        // Multi-function unit
        Op::Rro(_) | Op::MuFu(_) => SideEffect::None,

        // Double-precision float ALU
        Op::DAdd(_)
        | Op::DFma(_)
        | Op::DMnMx(_)
        | Op::DMul(_)
        | Op::DSetP(_) => SideEffect::None,

        // Integer ALU
        Op::BRev(_)
        | Op::Flo(_)
        | Op::PopC(_)
        | Op::IMad(_)
        | Op::IMul(_)
        | Op::BMsk(_)
        | Op::IAbs(_)
        | Op::IAdd2(_)
        | Op::IAdd2X(_)
        | Op::IAdd3(_)
        | Op::IAdd3X(_)
        | Op::IDp4(_)
        | Op::IMad64(_)
        | Op::IMnMx(_)
        | Op::ISetP(_)
        | Op::Lea(_)
        | Op::LeaX(_)
        | Op::Lop2(_)
        | Op::Lop3(_)
        | Op::SuClamp(_)
        | Op::SuBfm(_)
        | Op::SuEau(_)
        | Op::IMadSp(_)
        | Op::Shf(_)
        | Op::Shl(_)
        | Op::Shr(_)
        | Op::Bfe(_) => SideEffect::None,

        // Conversions
        Op::F2F(_) | Op::F2I(_) | Op::I2F(_) | Op::I2I(_) | Op::FRnd(_) => {
            SideEffect::None
        }

        // Move ops
        Op::Mov(_) | Op::Prmt(_) | Op::Sel(_) | Op::Sgxt(_) => SideEffect::None,
        Op::Shfl(_) => SideEffect::None,

        // Predicate ops
        Op::PLop3(_) | Op::PSetP(_) => SideEffect::None,

        // Uniform ops
        Op::R2UR(_) | Op::Redux(_) => SideEffect::None,

        // Texture ops
        Op::Tex(_)
        | Op::Tld(_)
        | Op::Tld4(_)
        | Op::Tmml(_)
        | Op::Txd(_)
        | Op::Txq(_) => SideEffect::None,

        // Surface ops
        Op::SuLd(op) => {
            if !split {
                op.mem_order.into()
            } else {
                match op.mem_order {
                    MemOrder::Constant => SideEffect::None,
                    MemOrder::Weak => SideEffect::MemRead(MemDomain::Global),
                    MemOrder::Strong(_) => SideEffect::MemWrite(MemDomain::Any),
                }
            }
        }
        Op::SuSt(_) | Op::SuStGa(_) => {
            if split {
                SideEffect::MemWrite(MemDomain::Global)
            } else {
                SideEffect::MemWrite(MemDomain::Any)
            }
        }
        Op::SuAtom(_) | Op::SuLdGa(_) => SideEffect::MemWrite(MemDomain::Any),

        // Memory ops
        Op::Ipa(_) | Op::Ldc(_) | Op::Ldcg(_) => SideEffect::None,
        Op::Ld(op) => {
            if !split {
                op.access.order.into()
            } else {
                match op.access.space {
                    MemSpace::Local => SideEffect::MemRead(MemDomain::Local),
                    MemSpace::Shared => SideEffect::MemRead(MemDomain::Shared),
                    MemSpace::Global(_) => match op.access.order {
                        MemOrder::Constant => SideEffect::None,
                        MemOrder::Weak => SideEffect::MemRead(MemDomain::Global),
                        MemOrder::Strong(_) => SideEffect::MemWrite(MemDomain::Any),
                    },
                }
            }
        }
        Op::St(op) => {
            if !split {
                SideEffect::MemWrite(MemDomain::Any)
            } else {
                match op.access.space {
                    MemSpace::Local => SideEffect::MemWrite(MemDomain::Local),
                    MemSpace::Shared => SideEffect::MemWrite(MemDomain::Shared),
                    MemSpace::Global(_) => match op.access.order {
                        MemOrder::Strong(_) => SideEffect::MemWrite(MemDomain::Any),
                        MemOrder::Weak | MemOrder::Constant => {
                            SideEffect::MemWrite(MemDomain::Global)
                        }
                    },
                }
            }
        }
        Op::Ldsm(_) => {
            if split {
                SideEffect::MemRead(MemDomain::Shared)
            } else {
                SideEffect::MemWrite(MemDomain::Any)
            }
        }
        Op::LdSharedLock(_)
        | Op::StSCheckUnlock(_)
        | Op::Atom(_)
        | Op::AL2P(_)
        | Op::ALd(_)
        | Op::ASt(_)
        | Op::CCtl(_)
        | Op::LdTram(_)
        | Op::MemBar(_) => SideEffect::MemWrite(MemDomain::Any),

        // Matrix ops
        Op::Imma(_) | Op::Hmma(_) | Op::Movm(_) => SideEffect::None,

        // Control-flow ops
        Op::BClear(_)
        | Op::Break(_)
        | Op::BSSy(_)
        | Op::BSync(_)
        | Op::SSy(_)
        | Op::Sync(_)
        | Op::Brk(_)
        | Op::PBk(_)
        | Op::Cont(_)
        | Op::PCnt(_)
        | Op::Bra(_)
        | Op::Exit(_)
        | Op::WarpSync(_) => SideEffect::Barrier,

        // We don't model the barrier register yet, so serialize these
        Op::BMov(_) => SideEffect::MemWrite(MemDomain::Any),

        // Geometry ops
        Op::Out(_) | Op::OutFinal(_) => SideEffect::Barrier,

        // TTU ops
        Op::TtuOpen(_)
        | Op::TtuMacroFuse(_)
        | Op::TtuGo(_)
        | Op::TtuLd(_)
        | Op::TtuSt(_) => SideEffect::Barrier,

        // Miscellaneous ops
        Op::Bar(_)
        | Op::TexDepBar(_)
        | Op::Kill(_)
        | Op::Nanosleep(_) => SideEffect::Barrier,
        Op::Isberd(_) | Op::Isbewr(_) | Op::ViLd(_) => {
            SideEffect::MemWrite(MemDomain::Any)
        }
        Op::CS2R(op) => {
            if op.can_reorder {
                SideEffect::None
            } else {
                SideEffect::Barrier
            }
        }
        Op::S2R(op) => {
            if op.can_reorder {
                SideEffect::None
            } else {
                SideEffect::Barrier
            }
        }
        Op::PixLd(_) | Op::Vote(_) | Op::Match(_) => SideEffect::None,
        Op::Nop(OpNop { label, .. }) => {
            if label.is_none() {
                SideEffect::None
            } else {
                SideEffect::Barrier
            }
        }

        // Virtual ops
        Op::Annotate(_)
        | Op::ParCopy(_)
        | Op::Swap(_)
        | Op::Copy(_)
        | Op::Undef(_) => SideEffect::None,

        Op::SrcBar(_)
        | Op::Pin(_)
        | Op::Unpin(_)
        | Op::PhiSrcs(_)
        | Op::PhiDsts(_)
        | Op::RegOut(_) => SideEffect::Barrier,
    }
}

pub fn estimate_block_weight(cfg: &CFG<BasicBlock>, block_idx: usize) -> u64 {
    let loop_depth = cfg.loop_depth(block_idx) as f32;
    10_f32.powf((loop_depth + 1.0).log2()) as u64
}

/// Try to guess how many cycles a variable latency instruction will take
///
/// These values are based on the cycle estimates from ["Dissecting the NVidia
/// Turing T4 GPU via Microbenchmarking"](https://arxiv.org/pdf/1903.07486).
/// Memory instructions were copied from L1 data cache latencies.
/// For instructions not mentioned in the paper, I made up numbers.
/// This could probably be improved.
pub fn estimate_variable_latency(sm: &ShaderModelInfo, op: &Op) -> u32 {
    if !sm.op_needs_scoreboard(op) {
        return 0;
    }

    match op {
        // Multi-function unit
        Op::Rro(_) | Op::MuFu(_) => 15,

        // Double-precision float ALU
        Op::DFma(_) | Op::DSetP(_) => 54,
        Op::DAdd(_) | Op::DMnMx(_) | Op::DMul(_) => 48,

        // Integer ALU
        Op::BRev(_) | Op::Flo(_) | Op::PopC(_) => 15,
        Op::IMad(_) | Op::IMul(_) => {
            assert!(sm.sm() < 70);
            86
        }

        // Conversions
        Op::F2F(_) | Op::F2I(_) | Op::I2F(_) | Op::I2I(_) | Op::FRnd(_) => 15,

        // Move ops
        Op::Shfl(_) => 15,

        // Uniform ops
        Op::Redux(_) | Op::R2UR(_) => 15,

        // Texture ops
        Op::Tex(_)
        | Op::Tld(_)
        | Op::Tld4(_)
        | Op::Tmml(_)
        | Op::Txd(_)
        | Op::Txq(_) => {
            if sm.sm() >= 70 && !nak_old_var_lat() {
                96
            } else {
                32
            }
        }

        // Surface ops
        Op::SuLd(_) | Op::SuLdGa(_) => {
            if sm.sm() >= 70 && !nak_old_var_lat() {
                96
            } else {
                32
            }
        }
        Op::SuSt(_) | Op::SuAtom(_) | Op::SuStGa(_) => 32,

        // Memory ops
        Op::Ldc(op) => {
            if sm.sm() >= 100 && !nak_old_var_lat() {
                match &op.cb.src_ref {
                    SrcRef::CBuf(CBufRef {
                        buf: CBuf::Binding(_),
                        ..
                    }) => 18,
                    SrcRef::CBuf(CBufRef {
                        buf: CBuf::BindlessSSA(_) | CBuf::BindlessUGPR(_),
                        ..
                    }) => 24,
                    _ => 18,
                }
            } else {
                4
            }
        }
        Op::Ldcg(_) => {
            if sm.sm() >= 100 && !nak_old_var_lat() {
                24
            } else {
                4
            }
        }

        Op::Ld(op) => {
            if sm.sm() >= 70 && !nak_old_var_lat() {
                match op.access.space {
                    MemSpace::Shared => 28,
                    MemSpace::Local => 36,
                    MemSpace::Global(_) => 80,
                }
            } else {
                32
            }
        }
        Op::Ldsm(_) => {
            if sm.sm() >= 70 && !nak_old_var_lat() {
                28
            } else {
                32
            }
        }
        Op::Atom(op) => {
            if sm.sm() >= 70 && !nak_old_var_lat() {
                match op.mem_space {
                    MemSpace::Shared => 28,
                    MemSpace::Local | MemSpace::Global(_) => 80,
                }
            } else {
                32
            }
        }
        Op::Movm(_)
        | Op::LdSharedLock(_)
        | Op::St(_)
        | Op::StSCheckUnlock(_)
        | Op::AL2P(_)
        | Op::ALd(_)
        | Op::ASt(_)
        | Op::Ipa(_)
        | Op::CCtl(_)
        | Op::LdTram(_)
        | Op::MemBar(_) => 32,

        // Control-flow ops
        Op::WarpSync(_) => 16,

        // Barrier
        Op::BMov(_) => 16,

        // Geometry ops
        Op::Out(_) | Op::OutFinal(_) => 2,

        // Miscellaneous ops
        Op::Bar(_)
        | Op::TexDepBar(_)
        | Op::CS2R(_)
        | Op::Isberd(_)
        | Op::Isbewr(_)
        | Op::ViLd(_)
        | Op::Kill(_)
        | Op::PixLd(_)
        | Op::S2R(_)
        | Op::Match(_) => 16,

        Op::Hmma(_) | Op::Imma(_) => 22,

        // TTU ops
        Op::TtuSt(_) => 1,
        Op::TtuLd(op) => {
            if op.close {
                2
            } else {
                1
            }
        }

        _ => panic!("Unknown variable latency op {op}"),
    }
}

#[derive(Default, Clone)]
pub struct NodeLabel {
    pub cycles_to_start: u32,
    pub num_uses: u32,

    /// The first cycle that the instruction can begin executing
    pub ready_cycle: u32,

    pub exec_latency: u32,
}

pub struct EdgeLabel {
    pub latency: u32,
}

pub type DepGraph = graph::Graph<NodeLabel, EdgeLabel>;

pub fn calc_statistics(g: &mut DepGraph) -> Vec<usize> {
    let mut initial_ready_list = Vec::new();
    for i in 0..g.nodes.len() {
        let cycles_to_start = g.nodes[i].label.cycles_to_start;
        let num_uses = g.nodes[i].outgoing_edges.len();
        if num_uses == 0 {
            initial_ready_list.push(i);
        }
        g.nodes[i].label.num_uses = num_uses.try_into().unwrap();
        for edge_idx in 0..num_uses {
            let head_idx = g.nodes[i].outgoing_edges[edge_idx].head_idx;
            let latency = g.nodes[i].outgoing_edges[edge_idx].label.latency;
            assert!(head_idx > i);
            g.nodes[head_idx].label.cycles_to_start = max(
                g.nodes[head_idx].label.cycles_to_start,
                cycles_to_start + latency,
            );
        }
    }

    initial_ready_list
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct ReadyInstr {
    cycles_to_start: u32,

    // We use the original instruction order as a final tie-breaker, the idea
    // being that the original schedule is often not too bad. Since we're
    // iterating in reverse order, that means scheduling the largest instruciton
    // index first.
    pub index: usize,
}

impl ReadyInstr {
    pub fn new<E>(g: &graph::Graph<NodeLabel, E>, i: usize) -> Self {
        let label = &g.nodes[i].label;
        // NodeLabel::cycles_to_start is cycles from the beginning of the
        // instruction to the top of the block, but we want from the end of the
        // instruction to the top of the block
        let cycles_to_start = label.cycles_to_start + label.exec_latency;
        ReadyInstr {
            cycles_to_start,
            index: i,
        }
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct FutureReadyInstr {
    /// The first cycle that the instruction can end executing
    pub ready_cycle: Reverse<u32>,
    pub index: usize,
}

#[allow(dead_code)]
pub fn save_graphviz(
    instrs: &[Box<Instr>],
    g: &DepGraph,
) -> std::io::Result<()> {
    // dot /tmp/instr_dep_graph.dot -Tsvg > /tmp/instr_dep_graph.svg

    use std::fs::File;
    use std::io::{BufWriter, Write};

    let file = File::create("/tmp/instr_dep_graph.dot")?;
    let mut w = BufWriter::new(file);

    writeln!(w, "digraph {{")?;
    for (i, instr) in instrs.iter().enumerate() {
        let l = &g.nodes[i].label;
        writeln!(
            w,
            "    {i} [label=\"{}\\n{}, {}\"];",
            instr, l.cycles_to_start, l.num_uses
        )?;
    }
    for (i, node) in g.nodes.iter().enumerate() {
        for j in &node.outgoing_edges {
            writeln!(
                w,
                "    {i} -> {} [label=\"{}\"];",
                j.head_idx, j.label.latency
            )?;
        }
    }
    writeln!(w, "}}")?;
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sm120_ldc_latency_modeling() {
        let sm120 = ShaderModelInfo::new(120, 48, 16, 65536);
        let sm89 = ShaderModelInfo::new(89, 48, 16, 65536);

        let bound_ldc: Op = OpLdc {
            dst: RegRef::new(RegFile::GPR, 0, 1).into(),
            cb: CBufRef {
                buf: CBuf::Binding(0),
                offset: 0,
            }
            .into(),
            offset: SrcRef::Zero.into(),
            mode: LdcMode::Indexed,
            mem_type: MemType::B32,
        }
        .into();
        let bindless_ldc: Op = OpLdc {
            dst: RegRef::new(RegFile::GPR, 0, 1).into(),
            cb: CBufRef {
                buf: CBuf::BindlessUGPR(RegRef::new(RegFile::UGPR, 0, 2)),
                offset: 0,
            }
            .into(),
            offset: SrcRef::Zero.into(),
            mode: LdcMode::Indexed,
            mem_type: MemType::B32,
        }
        .into();

        assert_eq!(estimate_variable_latency(&sm120, &bound_ldc), 18);
        assert_eq!(estimate_variable_latency(&sm120, &bindless_ldc), 24);
        assert_eq!(estimate_variable_latency(&sm89, &bound_ldc), 4);
        assert_eq!(estimate_variable_latency(&sm89, &bindless_ldc), 4);
    }
}
