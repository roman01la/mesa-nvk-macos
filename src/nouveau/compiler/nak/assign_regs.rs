// Copyright © 2022 Collabora, Ltd.
// SPDX-License-Identifier: MIT

use crate::api::{DEBUG, GetDebugFlags};
use crate::ir::*;
use crate::liveness::{BlockLiveness, Liveness, SimpleLiveness};

use compiler::union_find::UnionFind;
use mesa_util::bitset::BitSet;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use std::cmp::{Ordering, Reverse, max, min};

struct KillSet {
    set: FxHashSet<SSAValue>,
    vec: Vec<SSAValue>,
}

impl KillSet {
    pub fn new() -> KillSet {
        KillSet {
            set: Default::default(),
            vec: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.vec.len()
    }

    pub fn clear(&mut self) {
        self.set.clear();
        self.vec.clear();
    }

    pub fn insert(&mut self, ssa: SSAValue) {
        if self.set.insert(ssa) {
            self.vec.push(ssa);
        }
    }

    pub fn iter(&self) -> std::slice::Iter<'_, SSAValue> {
        self.vec.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.vec.is_empty()
    }
}

// These two helpers are carefully paired for the purposes of RA.
// src_ssa_ref() returns whatever SSARef is present in the source, if any.
// src_set_reg() overwrites that SSARef with a RegRef.
#[inline]
fn src_ssa_ref(src: &Src) -> Option<&[SSAValue]> {
    match &src.src_ref {
        SrcRef::SSA(ssa) => Some(&ssa[..]),
        SrcRef::CBuf(CBufRef {
            buf: CBuf::BindlessSSA(ssa),
            ..
        }) => Some(&ssa[..]),
        _ => None,
    }
}

#[inline]
fn src_set_reg(src: &mut Src, reg: RegRef) {
    match &mut src.src_ref {
        SrcRef::SSA(_) => {
            src.src_ref = reg.into();
        }
        SrcRef::CBuf(cb) => {
            debug_assert!(matches!(&cb.buf, CBuf::BindlessSSA(_)));
            debug_assert!(reg.file() == RegFile::UGPR && reg.comps() == 2);
            cb.buf = CBuf::BindlessUGPR(reg);
        }
        _ => (),
    }
}

#[derive(Clone)]
enum SSAUse {
    FixedReg(u32),
    Vec(SSARef),
}

struct SSAUseMap {
    ssa_map: FxHashMap<SSAValue, Vec<(usize, usize, SSAUse)>>,
}

impl SSAUseMap {
    fn add_fixed_reg_use(&mut self, bi: usize, ip: usize, ssa: SSAValue, reg: u32) {
        let v = self.ssa_map.entry(ssa).or_default();
        v.push((bi, ip, SSAUse::FixedReg(reg)));
    }

    fn add_vec_use(&mut self, bi: usize, ip: usize, vec: &[SSAValue]) {
        if vec.len() == 1 {
            return;
        }

        let ssa_ref = SSARef::new(vec);
        for ssa in vec.iter() {
            let v = self.ssa_map.entry(*ssa).or_default();
            v.push((bi, ip, SSAUse::Vec(ssa_ref.clone())));
        }
    }

    fn find_use_after(
        &self,
        ssa: SSAValue,
        bi: usize,
        ip: usize,
    ) -> Option<(usize, usize, &SSAUse)> {
        if let Some(v) = self.ssa_map.get(&ssa) {
            let p = v.partition_point(|(ubi, uip, _)| (*ubi, *uip) <= (bi, ip));
            if p == v.len() {
                None
            } else {
                let (ubi, uip, u) = &v[p];
                Some((*ubi, *uip, u))
            }
        } else {
            None
        }
    }

    fn find_first_use(&self, ssa: SSAValue) -> Option<&SSAUse> {
        let v = self.ssa_map.get(&ssa)?;
        for (_, _, u) in v {
            if matches!(u, SSAUse::FixedReg(_)) {
                return Some(u);
            }
        }
        v.first().map(|(_, _, u)| u)
    }

    pub fn add_block(&mut self, bi: usize, b: &BasicBlock) {
        for (ip, instr) in b.instrs.iter().enumerate() {
            match &instr.op {
                Op::RegOut(op) => {
                    for (i, src) in op.srcs.iter().enumerate() {
                        let out_reg = u32::try_from(i).unwrap();
                        if let Some(ssa) = src_ssa_ref(src) {
                            assert!(ssa.len() == 1);
                            self.add_fixed_reg_use(bi, ip, ssa[0], out_reg);
                        }
                    }
                }
                _ => {
                    // We don't care about predicates because they're scalar
                    for src in instr.srcs() {
                        if let Some(ssa) = src_ssa_ref(src) {
                            self.add_vec_use(bi, ip, ssa);
                        }
                    }
                }
            }
        }
    }

    pub fn for_function(f: &Function) -> SSAUseMap {
        let mut am = SSAUseMap {
            ssa_map: Default::default(),
        };
        for (bi, b) in f.blocks.iter().enumerate() {
            am.add_block(bi, b);
        }
        am
    }
}

/// Tracks phi webs, fixed phi-destination assignments, and downstream
/// vector/fixed-register uses of phi destinations.
///
/// During register assignment, we prefer:
/// 1. The exact fixed register of an already-allocated `Op::PhiDsts` fed by
///    this SSA value (eliminating backedge and merge copies directly).
/// 2. The web's assigned register (coalescing across sibling branches).
/// 3. Downstream `Op::RegOut` / vector-lane alignment hints propagated from
///    the web's `Op::PhiDsts` into its `Op::PhiSrcs`.
///
/// This heuristic is inspired by the "Aggressive pre-coalescing" described in
/// section 4 of Colombet et al 2011.
///
/// Q. Colombet, B. Boissinot, P. Brisk, S. Hack and F. Rastello,
///     "Graph-coloring and treescan register allocation using repairing," 2011
///     Proceedings of the 14th International Conference on Compilers,
///     Architectures and Synthesis for Embedded Systems (CASES), Taipei,
///     Taiwan, 2011, pp. 45-54, doi: 10.1145/2038698.2038708.
struct PhiWebs {
    uf: UnionFind<SSAValue, FxBuildHasher>,
    in_web: FxHashSet<SSAValue>,
    assignments: FxHashMap<SSAValue, u32>,
    phi_dst_regs: FxHashMap<Phi, u32>,
    ssa_to_phis: FxHashMap<SSAValue, Vec<Phi>>,
    web_dst_use: FxHashMap<SSAValue, SSAUse>,
}

impl PhiWebs {
    pub fn new(f: &Function, sum: &SSAUseMap) -> Self {
        let mut uf = UnionFind::new();
        let mut in_web: FxHashSet<SSAValue> = Default::default();
        let mut ssa_to_phis: FxHashMap<SSAValue, Vec<Phi>> = Default::default();

        // Populate uf with phi equivalence classes
        //
        // Note that we intentionally don't pay attention to move instructions
        // below - the assumption is that any move instructions at this point
        // were inserted by cssa-conversion and will hurt the coalescing
        for b_idx in 0..f.blocks.len() {
            let Some(phi_dsts) = f.blocks[b_idx].phi_dsts() else {
                continue;
            };
            let dsts: FxHashMap<Phi, &SSARef> = phi_dsts
                .dsts
                .iter()
                .map(|(idx, dst)| {
                    let ssa_ref = dst.as_ssa().expect("Expected ssa form");
                    (*idx, ssa_ref)
                })
                .collect();

            for pred_idx in f.blocks.pred_indices(b_idx) {
                let phi_srcs =
                    f.blocks[*pred_idx].phi_srcs().expect("Missing phi_srcs");
                for (src_idx, src) in phi_srcs.srcs.iter() {
                    let a = src.as_ssa().expect("Expected ssa form");
                    let b = dsts[src_idx];

                    assert_eq!(a.comps(), 1);
                    assert_eq!(b.comps(), 1);

                    uf.union(a[0], b[0]);
                    in_web.insert(a[0]);
                    in_web.insert(b[0]);

                    let phis = ssa_to_phis.entry(a[0]).or_default();
                    if !phis.contains(src_idx) {
                        phis.push(*src_idx);
                    }
                }
            }
        }

        // Propagate downstream FixedReg / Vec uses of phi_dsts onto their web
        let mut web_dst_use: FxHashMap<SSAValue, SSAUse> = Default::default();
        for b in f.blocks.iter() {
            let Some(phi_dsts) = b.phi_dsts() else {
                continue;
            };
            for (_, dst) in phi_dsts.dsts.iter() {
                let Some(ssa_ref) = dst.as_ssa() else {
                    continue;
                };
                let ssa = ssa_ref[0];
                let Some(u) = sum.find_first_use(ssa) else {
                    continue;
                };
                let web_id = uf.find(ssa);
                match web_dst_use.get(&web_id) {
                    None => {
                        web_dst_use.insert(web_id, u.clone());
                    }
                    Some(SSAUse::Vec(_))
                        if matches!(u, SSAUse::FixedReg(_)) =>
                    {
                        web_dst_use.insert(web_id, u.clone());
                    }
                    _ => (),
                }
            }
        }

        PhiWebs {
            uf,
            in_web,
            assignments: Default::default(),
            phi_dst_regs: Default::default(),
            ssa_to_phis,
            web_dst_use,
        }
    }

    pub fn get_exact_phi_dst_reg(&self, ssa: SSAValue) -> Option<u32> {
        let phis = self.ssa_to_phis.get(&ssa)?;
        let mut counts: Vec<(u32, u32)> = Vec::new();
        for phi in phis {
            if let Some(&reg) = self.phi_dst_regs.get(phi) {
                if let Some(entry) = counts.iter_mut().find(|(r, _)| *r == reg)
                {
                    entry.1 += 1;
                } else {
                    counts.push((reg, 1));
                }
            }
        }
        let mut best: Option<(u32, u32)> = None;
        for (reg, count) in counts {
            if best.is_none_or(|(_, bc)| count > bc) {
                best = Some((reg, count));
            }
        }
        best.map(|(reg, _)| reg)
    }

    pub fn get_web_reg(&mut self, ssa: SSAValue) -> Option<u32> {
        if !self.in_web.contains(&ssa) {
            return None;
        }
        let phi_web_id = self.uf.find(ssa);
        self.assignments.get(&phi_web_id).copied()
    }

    pub fn get_preferred_reg(&mut self, ssa: SSAValue) -> Option<u32> {
        self.get_exact_phi_dst_reg(ssa)
            .or_else(|| self.get_web_reg(ssa))
    }

    pub fn record_phi_dst(&mut self, phi: Phi, ssa: SSAValue, reg: u32) {
        self.phi_dst_regs.insert(phi, reg);
        if self.in_web.contains(&ssa) {
            let phi_web_id = self.uf.find(ssa);
            self.assignments.insert(phi_web_id, reg);
        }
    }

    pub fn record_ssa_assigned(&mut self, ssa: SSAValue, reg: u32) {
        if self.in_web.contains(&ssa) {
            let phi_web_id = self.uf.find(ssa);
            self.assignments.entry(phi_web_id).or_insert(reg);
        }
    }

    pub fn get_web_dst_use(&mut self, ssa: SSAValue) -> Option<SSAUse> {
        if !self.in_web.contains(&ssa) {
            return None;
        }
        let phi_web_id = self.uf.find(ssa);
        self.web_dst_use.get(&phi_web_id).cloned()
    }

    pub fn find_web_comp_in_vec(
        &mut self,
        ssa: SSAValue,
        vec: &SSARef,
    ) -> Option<u8> {
        let my_web = self.uf.find(ssa);
        for c in 0..vec.comps() {
            if self.uf.find(vec[usize::from(c)]) == my_web {
                return Some(c);
            }
        }
        None
    }
}

struct BlockReservations {
    expirations: FxHashMap<usize, Vec<(RegFile, u32, u8)>>,
    active_vec_keys: FxHashSet<(RegFile, usize, u32, u8)>,
}

impl BlockReservations {
    fn new() -> Self {
        Self {
            expirations: Default::default(),
            active_vec_keys: Default::default(),
        }
    }

    fn reserve_until(
        &mut self,
        ra: &mut RegAllocator,
        base: u32,
        comps: u8,
        expire_ip: usize,
    ) {
        let file = ra.file();
        if file == RegFile::Mem
            || comps == 0
            || base + u32::from(comps) > ra.num_regs
        {
            return;
        }
        ra.reserve_range(base, comps);
        self.expirations
            .entry(expire_ip)
            .or_default()
            .push((file, base, comps));
    }

    fn reserve_vec_until(
        &mut self,
        ra: &mut RegAllocator,
        base: u32,
        comps: u8,
        expire_ip: usize,
    ) {
        let file = ra.file();
        if file == RegFile::Mem
            || comps == 0
            || base + u32::from(comps) > ra.num_regs
        {
            return;
        }
        if self
            .active_vec_keys
            .insert((file, expire_ip, base, comps))
        {
            self.reserve_until(ra, base, comps, expire_ip);
        }
    }

    fn expire_at(&mut self, ra: &mut PerRegFile<RegAllocator>, ip: usize) {
        if let Some(list) = self.expirations.remove(&ip) {
            for (file, base, comps) in list {
                ra[file].unreserve_range(base, comps);
            }
        }
    }

    fn reserve_vec_lanes_for_ssa(
        &mut self,
        ra: &mut RegAllocator,
        ssa: SSAValue,
        reg: u32,
        b_idx: usize,
        ip: usize,
        block_end_ip: usize,
        sum: &SSAUseMap,
        phi_webs: &mut PhiWebs,
    ) {
        if ra.file() == RegFile::Mem {
            return;
        }
        if let Some((use_bi, use_ip, SSAUse::Vec(vec))) =
            sum.find_use_after(ssa, b_idx, ip)
        {
            if let Some(comp) =
                (0..vec.comps()).find(|&c| vec[usize::from(c)] == ssa)
            {
                let align = vec.comps().next_power_of_two();
                let vec_reg = reg & !u32::from(align - 1);
                if reg == vec_reg + u32::from(comp) {
                    let expire_ip = if use_bi == b_idx {
                        use_ip
                    } else {
                        block_end_ip
                    };
                    self.reserve_vec_until(ra, vec_reg, vec.comps(), expire_ip);
                }
            }
        } else if let Some(SSAUse::Vec(vec)) = phi_webs.get_web_dst_use(ssa) {
            if let Some(comp) = phi_webs.find_web_comp_in_vec(ssa, &vec) {
                let align = vec.comps().next_power_of_two();
                let vec_reg = reg & !u32::from(align - 1);
                if reg == vec_reg + u32::from(comp) {
                    self.reserve_vec_until(
                        ra,
                        vec_reg,
                        vec.comps(),
                        block_end_ip,
                    );
                }
            }
        }
    }
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum LiveRef {
    SSA(SSAValue),
    Phi(Phi),
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct LiveValue {
    pub live_ref: LiveRef,
    pub reg_ref: RegRef,
}

// We need a stable ordering of live values so that RA is deterministic
impl Ord for LiveValue {
    fn cmp(&self, other: &Self) -> Ordering {
        let s_file = u8::from(self.reg_ref.file());
        let o_file = u8::from(other.reg_ref.file());
        match s_file.cmp(&o_file) {
            Ordering::Equal => {
                let s_idx = self.reg_ref.base_idx();
                let o_idx = other.reg_ref.base_idx();
                s_idx.cmp(&o_idx)
            }
            ord => ord,
        }
    }
}

impl PartialOrd for LiveValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone)]
struct RegAllocator {
    file: RegFile,
    num_regs: u32,
    used: BitSet,
    pinned: BitSet,
    used_or_reserved: BitSet,
    reserved_counts: Vec<u32>,
    reg_ssa: Vec<Option<SSAValue>>,
    ssa_reg: FxHashMap<SSAValue, u32>,
}

impl RegAllocator {
    pub fn new(file: RegFile, num_regs: u32) -> Self {
        Self {
            file: file,
            num_regs: num_regs,
            used: Default::default(),
            pinned: Default::default(),
            used_or_reserved: Default::default(),
            reserved_counts: Vec::new(),
            reg_ssa: Vec::new(),
            ssa_reg: Default::default(),
        }
    }

    fn file(&self) -> RegFile {
        self.file
    }

    pub fn num_regs_used(&self) -> u32 {
        self.ssa_reg.len().try_into().unwrap()
    }

    pub fn reg_is_used(&self, reg: u32) -> bool {
        self.used.contains(reg.try_into().unwrap())
    }

    pub fn reg_is_pinned(&self, reg: u32) -> bool {
        self.pinned.contains(reg.try_into().unwrap())
    }

    pub fn try_get_reg(&self, ssa: SSAValue) -> Option<u32> {
        self.ssa_reg.get(&ssa).cloned()
    }

    pub fn try_get_ssa(&self, reg: u32) -> Option<SSAValue> {
        if self.reg_is_used(reg) {
            Some(self.reg_ssa[usize::try_from(reg).unwrap()].unwrap())
        } else {
            None
        }
    }

    pub fn try_get_vec_reg(&self, vec: &[SSAValue]) -> Option<u32> {
        let reg = self.try_get_reg(vec[0])?;
        let comps = u8::try_from(vec.len()).unwrap();

        let align = u32::from(comps).next_power_of_two();
        if reg % align != 0 {
            return None;
        }

        for c in 1..comps {
            let ssa = vec[usize::from(c)];
            if self.try_get_reg(ssa) != Some(reg + u32::from(c)) {
                return None;
            }
        }
        Some(reg)
    }

    pub fn free_ssa(&mut self, ssa: SSAValue) -> u32 {
        assert!(ssa.file() == self.file);
        let reg = self.ssa_reg.remove(&ssa).unwrap();
        assert!(self.reg_is_used(reg));
        let reg_usize = usize::try_from(reg).unwrap();
        assert!(self.reg_ssa[reg_usize] == Some(ssa));
        self.used.remove(reg_usize);
        self.pinned.remove(reg_usize);
        if self.reserved_counts.get(reg_usize).copied().unwrap_or(0) == 0 {
            self.used_or_reserved.remove(reg_usize);
        }
        reg
    }

    pub fn assign_reg(&mut self, ssa: SSAValue, reg: u32) {
        assert!(ssa.file() == self.file);
        assert!(reg < self.num_regs);
        assert!(!self.reg_is_used(reg));

        let reg_usize = usize::try_from(reg).unwrap();
        if reg_usize >= self.reg_ssa.len() {
            self.reg_ssa.resize(reg_usize + 1, None);
        }
        self.reg_ssa[reg_usize] = Some(ssa);
        let old = self.ssa_reg.insert(ssa, reg);
        assert!(old.is_none());
        self.used.insert(reg_usize);
        self.used_or_reserved.insert(reg_usize);
    }

    pub fn pin_reg(&mut self, reg: u32) {
        assert!(self.reg_is_used(reg));
        self.pinned.insert(reg.try_into().unwrap());
    }

    pub fn reserve_reg(&mut self, reg: u32) {
        if self.file == RegFile::Mem || reg >= self.num_regs {
            return;
        }
        let idx = usize::try_from(reg).unwrap();
        if idx >= self.reserved_counts.len() {
            self.reserved_counts.resize(idx + 1, 0);
        }
        if self.reserved_counts[idx] == 0 {
            self.used_or_reserved.insert(idx);
        }
        self.reserved_counts[idx] += 1;
    }

    pub fn unreserve_reg(&mut self, reg: u32) {
        if self.file == RegFile::Mem || reg >= self.num_regs {
            return;
        }
        let idx = usize::try_from(reg).unwrap();
        if idx < self.reserved_counts.len() && self.reserved_counts[idx] > 0 {
            self.reserved_counts[idx] -= 1;
            if self.reserved_counts[idx] == 0 && !self.used.contains(idx) {
                self.used_or_reserved.remove(idx);
            }
        }
    }

    pub fn reserve_range(&mut self, base: u32, comps: u8) {
        for c in 0..u32::from(comps) {
            self.reserve_reg(base + c);
        }
    }

    pub fn unreserve_range(&mut self, base: u32, comps: u8) {
        for c in 0..u32::from(comps) {
            self.unreserve_reg(base + c);
        }
    }

    pub fn clear_reservations(&mut self) {
        self.reserved_counts.clear();
        self.used_or_reserved = self.used.clone();
    }

    fn reg_range_is_unset(set: &BitSet, reg: u32, comps: u8) -> bool {
        for c in 0..u32::from(comps) {
            if set.contains((reg + c).try_into().unwrap()) {
                return false;
            }
        }
        true
    }

    fn try_find_unset_reg_range(
        &self,
        set: &BitSet,
        start_reg: u32,
        comps: u8,
        align_mul: u8,
        align_offset: u8,
    ) -> Option<u32> {
        let res = set.find_aligned_unset_range(
            start_reg.try_into().unwrap(),
            comps.into(),
            align_mul.into(),
            align_offset.into(),
        );
        let res = u32::try_from(res).unwrap();
        if res + u32::from(comps) <= self.num_regs {
            Some(res)
        } else {
            None
        }
    }

    pub fn try_find_unused_reg_range(
        &self,
        start_reg: u32,
        comps: u8,
        align_mul: u8,
        align_offset: u8,
    ) -> Option<u32> {
        self.try_find_unset_reg_range(
            &self.used,
            start_reg,
            comps,
            align_mul,
            align_offset,
        )
    }

    pub fn try_find_unreserved_unused_reg_range(
        &self,
        start_reg: u32,
        comps: u8,
        align_mul: u8,
        align_offset: u8,
    ) -> Option<u32> {
        if self.file == RegFile::Mem {
            return self.try_find_unused_reg_range(
                start_reg,
                comps,
                align_mul,
                align_offset,
            );
        }
        self.try_find_unset_reg_range(
            &self.used_or_reserved,
            start_reg,
            comps,
            align_mul,
            align_offset,
        )
    }

    pub fn try_find_best_unused_reg_range(
        &self,
        start_reg: u32,
        comps: u8,
        align_mul: u8,
        align_offset: u8,
    ) -> Option<u32> {
        self.try_find_unreserved_unused_reg_range(
            start_reg,
            comps,
            align_mul,
            align_offset,
        )
        .or_else(|| {
            self.try_find_unused_reg_range(
                start_reg,
                comps,
                align_mul,
                align_offset,
            )
        })
    }

    fn try_alloc_for_vec_siblings(
        &mut self,
        ssa: SSAValue,
        comp: u8,
        sibling_regs: &[Option<u32>],
    ) -> Option<u32> {
        let comps = u8::try_from(sibling_regs.len()).unwrap();
        let align = comps.next_power_of_two();

        let mut best: Option<(u32, u32)> = None;
        for (c_usize, other_opt) in sibling_regs.iter().enumerate() {
            let c = u8::try_from(c_usize).unwrap();
            if c == comp {
                continue;
            }
            let Some(other_reg) = *other_opt else {
                continue;
            };

            let vec_reg = other_reg & !u32::from(align - 1);
            if other_reg != vec_reg + u32::from(c) {
                continue;
            }
            if vec_reg + u32::from(comps) > self.num_regs {
                continue;
            }

            let reg = vec_reg + u32::from(comp);
            if self.reg_is_used(reg) {
                continue;
            }

            let mut matches = 0_u32;
            for (c2_usize, reg2_opt) in sibling_regs.iter().enumerate() {
                if c2_usize != usize::from(comp)
                    && *reg2_opt == Some(vec_reg + u32::try_from(c2_usize).unwrap())
                {
                    matches += 1;
                }
            }
            if best.is_none_or(|(_, bm)| matches > bm) {
                best = Some((reg, matches));
            }
        }

        if let Some((reg, _)) = best {
            self.assign_reg(ssa, reg);
            return Some(reg);
        }

        // We weren't able to pair it with an already allocated register, so
        // try to find an aligned place where the entire vector would fit
        // (preferring unreserved registers).
        if let Some(base_reg) =
            self.try_find_best_unused_reg_range(0, comps, align, 0)
        {
            let reg = base_reg + u32::from(comp);
            self.assign_reg(ssa, reg);
            return Some(reg);
        }

        // Under high pressure where no full vector range is free, at least
        // place this scalar at its aligned lane offset (reg % align == comp).
        if let Some(reg) =
            self.try_find_best_unused_reg_range(0, 1, align, comp)
        {
            self.assign_reg(ssa, reg);
            return Some(reg);
        }

        None
    }

    pub fn alloc_scalar(
        &mut self,
        b_idx: usize,
        ip: usize,
        sum: &SSAUseMap,
        phi_webs: &mut PhiWebs,
        ssa: SSAValue,
    ) -> u32 {
        // Priority 1: Exact fixed register of an already-allocated PhiDsts
        if let Some(reg) = phi_webs.get_exact_phi_dst_reg(ssa) {
            if reg < self.num_regs && !self.reg_is_used(reg) {
                self.assign_reg(ssa, reg);
                phi_webs.record_ssa_assigned(ssa, reg);
                return reg;
            }
        }

        // Priority 2: Bias register assignment using phi-web coalescing
        if let Some(reg) = phi_webs.get_web_reg(ssa) {
            if reg < self.num_regs && !self.reg_is_used(reg) {
                self.assign_reg(ssa, reg);
                phi_webs.record_ssa_assigned(ssa, reg);
                return reg;
            }
        }

        // Priority 3: Direct SSAUseMap heuristics (same-block or cross-block)
        if let Some((_, _, u)) = sum.find_use_after(ssa, b_idx, ip) {
            match u {
                SSAUse::FixedReg(reg) => {
                    if *reg < self.num_regs && !self.reg_is_used(*reg) {
                        self.assign_reg(ssa, *reg);
                        phi_webs.record_ssa_assigned(ssa, *reg);
                        return *reg;
                    }
                }
                SSAUse::Vec(vec) => {
                    let mut comp = u8::MAX;
                    let mut sibling_regs = [None; 16];
                    let comps = usize::from(vec.comps());
                    for c in 0..comps {
                        let s = vec[c];
                        if s == ssa && comp == u8::MAX {
                            comp = u8::try_from(c).unwrap();
                        } else {
                            sibling_regs[c] = self.try_get_reg(s);
                        }
                    }
                    assert!(comp < vec.comps());

                    if let Some(reg) = self.try_alloc_for_vec_siblings(
                        ssa,
                        comp,
                        &sibling_regs[..comps],
                    ) {
                        phi_webs.record_ssa_assigned(ssa, reg);
                        return reg;
                    }
                }
            }
        }

        // Priority 4: Downstream PhiDsts FixedReg / Vec use via PhiWeb
        if let Some(u) = phi_webs.get_web_dst_use(ssa) {
            match u {
                SSAUse::FixedReg(reg) => {
                    if reg < self.num_regs && !self.reg_is_used(reg) {
                        self.assign_reg(ssa, reg);
                        phi_webs.record_ssa_assigned(ssa, reg);
                        return reg;
                    }
                }
                SSAUse::Vec(vec) => {
                    if let Some(comp) = phi_webs.find_web_comp_in_vec(ssa, &vec)
                    {
                        let mut sibling_regs = [None; 16];
                        let comps = usize::from(vec.comps());
                        for c in 0..comps {
                            if c != usize::from(comp) {
                                let other = vec[c];
                                sibling_regs[c] = self
                                    .try_get_reg(other)
                                    .or_else(|| phi_webs.get_preferred_reg(other));
                            }
                        }
                        if let Some(reg) = self.try_alloc_for_vec_siblings(
                            ssa,
                            comp,
                            &sibling_regs[..comps],
                        ) {
                            phi_webs.record_ssa_assigned(ssa, reg);
                            return reg;
                        }
                    }
                }
            }
        }

        // Priority 5: Lowest free register, avoiding soft-reserved lanes
        let reg = self
            .try_find_best_unused_reg_range(0, 1, 1, 0)
            .expect("Failed to find free register");
        self.assign_reg(ssa, reg);
        phi_webs.record_ssa_assigned(ssa, reg);
        reg
    }
}

struct VecRegAllocator<'a> {
    ra: &'a mut RegAllocator,
    pcopy: OpParCopy,
    pinned: BitSet,
    evicted: FxHashMap<SSAValue, u32>,
}

impl<'a> VecRegAllocator<'a> {
    fn new(ra: &'a mut RegAllocator) -> Self {
        let pinned = ra.pinned.clone();
        VecRegAllocator {
            ra,
            pcopy: OpParCopy::new(),
            pinned,
            evicted: Default::default(),
        }
    }

    fn file(&self) -> RegFile {
        self.ra.file()
    }

    fn pin_reg(&mut self, reg: u32) {
        self.pinned.insert(reg.try_into().unwrap());
    }

    fn pin_reg_range(&mut self, reg: u32, comps: u8) {
        for c in 0..u32::from(comps) {
            self.pin_reg(reg + c);
        }
    }

    fn reg_is_pinned(&self, reg: u32) -> bool {
        self.pinned.contains(reg.try_into().unwrap())
    }

    fn reg_range_is_unpinned(&self, reg: u32, comps: u8) -> bool {
        RegAllocator::reg_range_is_unset(&self.pinned, reg, comps)
    }

    fn assign_pin_reg(&mut self, ssa: SSAValue, reg: u32) -> RegRef {
        self.pin_reg(reg);
        self.ra.assign_reg(ssa, reg);
        RegRef::new(self.file(), reg, 1)
    }

    pub fn assign_pin_vec_reg(&mut self, vec: &SSARef, reg: u32) -> RegRef {
        for c in 0..vec.comps() {
            let ssa = vec[usize::from(c)];
            self.assign_pin_reg(ssa, reg + u32::from(c));
        }
        RegRef::new(self.file(), reg, vec.comps())
    }

    fn try_find_unpinned_reg_range(
        &self,
        start_reg: u32,
        comps: u8,
        align_mul: u8,
        align_offset: u8,
    ) -> Option<u32> {
        self.ra.try_find_unset_reg_range(
            &self.pinned,
            start_reg,
            comps,
            align_mul,
            align_offset,
        )
    }

    pub fn evict_ssa(&mut self, ssa: SSAValue, old_reg: u32) {
        assert!(ssa.file() == self.file());
        assert!(!self.reg_is_pinned(old_reg));
        self.evicted.insert(ssa, old_reg);
    }

    pub fn evict_reg_if_used(&mut self, reg: u32) {
        assert!(!self.reg_is_pinned(reg));

        if let Some(ssa) = self.ra.try_get_ssa(reg) {
            self.ra.free_ssa(ssa);
            self.evict_ssa(ssa, reg);
        }
    }

    fn move_ssa_to_reg(&mut self, ssa: SSAValue, new_reg: u32) {
        if let Some(old_reg) = self.ra.try_get_reg(ssa) {
            assert!(!self.evicted.contains_key(&ssa));
            assert!(!self.reg_is_pinned(old_reg));

            if new_reg == old_reg {
                self.pin_reg(new_reg);
            } else {
                self.ra.free_ssa(ssa);
                self.evict_reg_if_used(new_reg);

                self.pcopy.push(
                    RegRef::new(self.file(), new_reg, 1).into(),
                    RegRef::new(self.file(), old_reg, 1).into(),
                );

                self.assign_pin_reg(ssa, new_reg);
            }
        } else if let Some(old_reg) = self.evicted.remove(&ssa) {
            self.evict_reg_if_used(new_reg);

            self.pcopy.push(
                RegRef::new(self.file(), new_reg, 1).into(),
                RegRef::new(self.file(), old_reg, 1).into(),
            );

            self.assign_pin_reg(ssa, new_reg);
        } else {
            panic!("Unknown SSA value");
        }
    }

    fn find_evicted_target_reg(
        &self,
        ssa: SSAValue,
        b_idx: usize,
        ip: usize,
        sum: &SSAUseMap,
        phi_webs: &mut PhiWebs,
    ) -> u32 {
        // First, try to relocate the evicted value directly into its preferred
        // PhiWeb or FixedReg register if free and unpinned.
        if let Some(reg) = phi_webs.get_preferred_reg(ssa).or_else(|| {
            if let Some((_, _, SSAUse::FixedReg(r))) =
                sum.find_use_after(ssa, b_idx, ip)
            {
                Some(*r)
            } else {
                None
            }
        }) {
            if reg < self.ra.num_regs
                && !self.ra.reg_is_used(reg)
                && !self.reg_is_pinned(reg)
            {
                return reg;
            }
        }

        // Next, prefer an unreserved, unused, unpinned register.
        let mut next_reg = 0;
        while let Some(reg) = self
            .ra
            .try_find_unreserved_unused_reg_range(next_reg, 1, 1, 0)
        {
            if !self.reg_is_pinned(reg) {
                return reg;
            }
            next_reg = reg + 1;
        }

        // Fallback to any unused, unpinned register.
        let mut next_reg = 0;
        loop {
            let reg = self
                .ra
                .try_find_unused_reg_range(next_reg, 1, 1, 0)
                .expect("Failed to find free register");
            if !self.reg_is_pinned(reg) {
                return reg;
            }
            next_reg = reg + 1;
        }
    }

    fn finish(
        mut self,
        b_idx: usize,
        ip: usize,
        sum: &SSAUseMap,
        phi_webs: &mut PhiWebs,
        pcopy: &mut OpParCopy,
    ) {
        pcopy.dsts_srcs.append(&mut self.pcopy.dsts_srcs);

        if !self.evicted.is_empty() {
            // Sort so we get determinism, even if the hash map order changes
            // from one run to another or due to rust compiler updates.
            let mut evicted: Vec<_> = self.evicted.drain().collect();
            evicted.sort_by_key(|(_, reg)| *reg);

            for (ssa, old_reg) in evicted {
                let new_reg =
                    self.find_evicted_target_reg(ssa, b_idx, ip, sum, phi_webs);

                pcopy.push(
                    RegRef::new(self.file(), new_reg, 1).into(),
                    RegRef::new(self.file(), old_reg, 1).into(),
                );
                self.assign_pin_reg(ssa, new_reg);
            }
        }
    }

    pub fn try_get_vec_reg(&self, vec: &[SSAValue]) -> Option<u32> {
        self.ra.try_get_vec_reg(vec)
    }

    fn collect_vector_cost(&self, vec: &[SSAValue], vec_reg: u32) -> (u32, u32) {
        let comps = vec.len();
        debug_assert!(comps <= 16);

        let mut moves = 0_u32;
        let mut evictions = 0_u32;
        let mut src_lane = [None; 16];

        for c in 0..comps {
            let target = vec_reg + u32::try_from(c).unwrap();
            let cur = self.ra.try_get_reg(vec[c]);
            if cur != Some(target) {
                moves += 1;
                if let Some(r) = cur {
                    if r >= vec_reg
                        && r < vec_reg + u32::try_from(comps).unwrap()
                    {
                        src_lane[c] = Some(usize::try_from(r - vec_reg).unwrap());
                    }
                }
            }

            if let Some(occ_ssa) = self.ra.try_get_ssa(target) {
                if !vec.contains(&occ_ssa) {
                    evictions += 1;
                    moves += 1;
                }
            }
        }

        // Count permutation cycles among lanes within vec_reg..vec_reg+comps.
        // Each cycle of length >= 2 adds 1 extra copy via tmp in lower_par_copies.
        let mut visited = [false; 16];
        for start in 0..comps {
            if visited[start] || src_lane[start].is_none() {
                continue;
            }
            let mut in_path = [false; 16];
            let mut cur = start;
            while let Some(next) = src_lane[cur] {
                if in_path[cur] {
                    moves += 1;
                    break;
                }
                if visited[cur] {
                    break;
                }
                in_path[cur] = true;
                visited[cur] = true;
                cur = next;
            }
            if !in_path[cur] {
                visited[cur] = true;
            }
        }

        (moves, evictions)
    }

    pub fn collect_vector(&mut self, vec: &[SSAValue]) -> RegRef {
        if let Some(reg) = self.try_get_vec_reg(vec) {
            let comps = u8::try_from(vec.len()).unwrap();
            self.pin_reg_range(reg, comps);
            return RegRef::new(self.file(), reg, comps);
        }

        let comps = u8::try_from(vec.len()).unwrap();
        let align = comps.next_power_of_two();

        let unused_reg =
            self.ra.try_find_best_unused_reg_range(0, comps, align, 0);

        let reg = if comps == 1 {
            unused_reg
                .or_else(|| self.try_find_unpinned_reg_range(0, 1, 1, 0))
                .expect("Failed to find an unpinned register range")
        } else {
            // Evaluate all in-place aligned candidates derived from current
            // component registers and pick the one with minimum total MOV cost.
            let mut best_in_place: Option<(u32, u32, u32)> = None;
            for c in 0..comps {
                let ssa = vec[usize::from(c)];
                let Some(comp_reg) = self.ra.try_get_reg(ssa) else {
                    continue;
                };
                let vec_reg = comp_reg & !u32::from(align - 1);
                if vec_reg + u32::from(comps) > self.ra.num_regs {
                    continue;
                }
                if !self.reg_range_is_unpinned(vec_reg, comps) {
                    continue;
                }
                if best_in_place.is_some_and(|(_, _, r)| r == vec_reg) {
                    continue;
                }
                let (moves, evictions) = self.collect_vector_cost(vec, vec_reg);
                let cand = (moves, evictions, vec_reg);
                if best_in_place.is_none_or(|b| cand < b) {
                    best_in_place = Some(cand);
                }
            }

            if let Some(u_reg) = unused_reg {
                if let Some((moves, _, best_reg)) = best_in_place {
                    if moves < u32::from(comps) {
                        best_reg
                    } else {
                        u_reg
                    }
                } else {
                    u_reg
                }
            } else {
                let mut best = best_in_place;
                if let Some(fb_reg) =
                    self.try_find_unpinned_reg_range(0, comps, align, 0)
                {
                    let (moves, evictions) =
                        self.collect_vector_cost(vec, fb_reg);
                    let cand = (moves, evictions, fb_reg);
                    if best.is_none_or(|b| cand < b) {
                        best = Some(cand);
                    }
                }
                best.map(|(_, _, r)| r)
                    .expect("Failed to find an unpinned register range")
            }
        };

        for c in 0..comps {
            let ssa = vec[usize::from(c)];
            self.move_ssa_to_reg(ssa, reg + u32::from(c));
        }

        RegRef::new(self.file(), reg, comps)
    }

    pub fn alloc_vector(
        &mut self,
        vec: &SSARef,
        hint_reg: Option<u32>,
    ) -> RegRef {
        let comps = vec.comps();
        let align = comps.next_power_of_two();

        if let Some(h) = hint_reg {
            if h + u32::from(comps) <= self.ra.num_regs
                && RegAllocator::reg_range_is_unset(&self.ra.used, h, comps)
            {
                return self.assign_pin_vec_reg(vec, h);
            }
        }

        if let Some(reg) =
            self.ra.try_find_best_unused_reg_range(0, comps, align, 0)
        {
            return self.assign_pin_vec_reg(vec, reg);
        }

        let reg = if let Some(h) = hint_reg {
            if h + u32::from(comps) <= self.ra.num_regs
                && self.reg_range_is_unpinned(h, comps)
            {
                h
            } else {
                self.try_find_unpinned_reg_range(0, comps, align, 0)
                    .expect("Failed to find an unpinned register range")
            }
        } else {
            self.try_find_unpinned_reg_range(0, comps, align, 0)
                .expect("Failed to find an unpinned register range")
        };

        for c in 0..comps {
            self.evict_reg_if_used(reg + u32::from(c));
        }
        self.assign_pin_vec_reg(vec, reg)
    }

    pub fn free_killed(&mut self, killed: &KillSet) {
        for ssa in killed.iter() {
            if ssa.file() == self.file() {
                self.ra.free_ssa(*ssa);
            }
        }
    }
}

impl Drop for VecRegAllocator<'_> {
    fn drop(&mut self) {
        assert!(self.evicted.is_empty());
    }
}

fn find_vec_dst_hint(
    ssa_vec: &SSARef,
    b_idx: usize,
    ip: usize,
    sum: &SSAUseMap,
    phi_webs: &mut PhiWebs,
    ra: &RegAllocator,
) -> Option<u32> {
    let comps = ssa_vec.comps();
    let align = comps.next_power_of_two();
    let mut votes: Vec<(u32, u32)> = Vec::new();

    for c in 0..comps {
        let ssa = ssa_vec[usize::from(c)];
        let pref = phi_webs.get_preferred_reg(ssa).or_else(|| {
            if let Some((_, _, SSAUse::FixedReg(r))) =
                sum.find_use_after(ssa, b_idx, ip)
            {
                Some(*r)
            } else if let Some(SSAUse::FixedReg(r)) =
                phi_webs.get_web_dst_use(ssa)
            {
                Some(r)
            } else {
                None
            }
        });
        let Some(r) = pref else {
            continue;
        };
        let base = r & !u32::from(align - 1);
        if r == base + u32::from(c) && base + u32::from(comps) <= ra.num_regs {
            if let Some(entry) = votes.iter_mut().find(|(b, _)| *b == base) {
                entry.1 += 1;
            } else {
                votes.push((base, 1));
            }
        }
    }

    let mut best: Option<(u32, u32)> = None;
    for (base, count) in votes {
        if best.is_none_or(|(_, bc)| count > bc) {
            best = Some((base, count));
        }
    }
    best.map(|(base, _)| base)
}

fn instr_remap_srcs_file(instr: &mut Instr, ra: &mut VecRegAllocator) {
    // Collect vector sources first since those may silently pin some of our
    // scalar sources.
    for src in instr.srcs_mut() {
        if let Some(ssa) = src_ssa_ref(src) {
            if ssa.file() == ra.file() && ssa.len() > 1 {
                let reg = ra.collect_vector(ssa);
                src_set_reg(src, reg);
            }
        }
    }

    if let PredRef::SSA(pred) = instr.pred.pred_ref {
        if pred.file() == ra.file() {
            instr.pred.pred_ref = ra.collect_vector(&[pred]).into();
        }
    }

    for src in instr.srcs_mut() {
        if let Some(ssa) = src_ssa_ref(src) {
            if ssa.file() == ra.file() && ssa.len() == 1 {
                let reg = ra.collect_vector(ssa);
                src_set_reg(src, reg);
            }
        }
    }
}

fn instr_alloc_scalar_dsts_file(
    instr: &mut Instr,
    b_idx: usize,
    ip: usize,
    block_end_ip: usize,
    sum: &SSAUseMap,
    phi_webs: &mut PhiWebs,
    reservations: &mut BlockReservations,
    ra: &mut RegAllocator,
) {
    for dst in instr.dsts_mut() {
        if let Dst::SSA(ssa) = dst {
            if ssa.file() == ra.file() {
                assert!(ssa.comps() == 1);
                let ssa_val = ssa[0];
                let reg = ra.alloc_scalar(b_idx, ip, sum, phi_webs, ssa_val);
                reservations.reserve_vec_lanes_for_ssa(
                    ra,
                    ssa_val,
                    reg,
                    b_idx,
                    ip,
                    block_end_ip,
                    sum,
                    phi_webs,
                );
                *dst = RegRef::new(ra.file(), reg, 1).into();
            }
        }
    }
}

fn instr_assign_regs_file(
    instr: &mut Instr,
    b_idx: usize,
    ip: usize,
    block_end_ip: usize,
    sum: &SSAUseMap,
    phi_webs: &mut PhiWebs,
    reservations: &mut BlockReservations,
    killed: &KillSet,
    pcopy: &mut OpParCopy,
    ra: &mut RegAllocator,
) {
    struct VecDst {
        dst_idx: usize,
        comps: u8,
        killed: Option<SSARef>,
        hint_reg: Option<u32>,
        reg: u32,
    }

    let mut vec_dsts = Vec::new();
    let mut vec_dst_comps = 0;
    for (i, dst) in instr.dsts().iter().enumerate() {
        if let Dst::SSA(ssa) = dst {
            if ssa.file() == ra.file() && ssa.comps() > 1 {
                let hint_reg =
                    find_vec_dst_hint(ssa, b_idx, ip, sum, phi_webs, ra);
                vec_dsts.push(VecDst {
                    dst_idx: i,
                    comps: ssa.comps(),
                    killed: None,
                    hint_reg,
                    reg: u32::MAX,
                });
                vec_dst_comps += ssa.comps();
            }
        }
    }

    // No vector destinations is the easy case
    if vec_dst_comps == 0 {
        let mut vra = VecRegAllocator::new(ra);
        instr_remap_srcs_file(instr, &mut vra);
        vra.free_killed(killed);
        vra.finish(b_idx, ip, sum, phi_webs, pcopy);
        instr_alloc_scalar_dsts_file(
            instr,
            b_idx,
            ip,
            block_end_ip,
            sum,
            phi_webs,
            reservations,
            ra,
        );
        return;
    }

    // Predicates can't be vectors.  This lets us ignore instr.pred in our
    // analysis for the cases below. Only the easy case above needs to care
    // about them.
    assert!(!ra.file().is_predicate());

    let mut avail = killed.set.clone();
    let mut killed_vecs = Vec::new();
    for src in instr.srcs() {
        if let Some(vec) = src_ssa_ref(src) {
            if vec.len() > 1 {
                let mut vec_killed = true;
                for ssa in vec.iter() {
                    if ssa.file() != ra.file() || !avail.contains(ssa) {
                        vec_killed = false;
                        break;
                    }
                }
                if vec_killed {
                    for ssa in vec.iter() {
                        avail.remove(ssa);
                    }
                    killed_vecs.push(SSARef::new(vec));
                }
            }
        }
    }

    vec_dsts.sort_by_key(|v| v.comps);
    killed_vecs.sort_by_key(|v| v.comps());

    let mut claimed = ra.used.clone();
    let mut claimed_or_reserved = ra.used_or_reserved.clone();
    let mut vec_dsts_map_to_killed_srcs = true;
    let mut could_trivially_allocate = true;
    let mut trivial_matches_better_hint = false;

    for vec_dst in vec_dsts.iter_mut().rev() {
        while let Some(src) = killed_vecs.pop() {
            if src.comps() >= vec_dst.comps {
                vec_dst.killed = Some(src);
                break;
            }
        }
        if vec_dst.killed.is_none() {
            vec_dsts_map_to_killed_srcs = false;
        }

        let align = vec_dst.comps.next_power_of_two();
        let chosen = if let Some(h) = vec_dst.hint_reg {
            if h + u32::from(vec_dst.comps) <= ra.num_regs
                && RegAllocator::reg_range_is_unset(&claimed, h, vec_dst.comps)
            {
                let killed_already_matches = vec_dst
                    .killed
                    .as_ref()
                    .and_then(|kv| ra.try_get_vec_reg(kv))
                    == Some(h);
                if !killed_already_matches {
                    trivial_matches_better_hint = true;
                }
                Some(h)
            } else {
                None
            }
        } else {
            None
        }
        .or_else(|| {
            if ra.file() != RegFile::Mem {
                ra.try_find_unset_reg_range(
                    &claimed_or_reserved,
                    0,
                    vec_dst.comps,
                    align,
                    0,
                )
            } else {
                None
            }
        })
        .or_else(|| {
            ra.try_find_unset_reg_range(&claimed, 0, vec_dst.comps, align, 0)
        });

        if let Some(reg) = chosen {
            vec_dst.reg = reg;
            for c in 0..u32::from(vec_dst.comps) {
                let idx = usize::try_from(reg + c).unwrap();
                claimed.insert(idx);
                claimed_or_reserved.insert(idx);
            }
        } else {
            could_trivially_allocate = false;
        }
    }

    let mut hint_free_after_kill = false;
    if vec_dsts.iter().any(|v| v.hint_reg.is_some_and(|h| v.reg != h)) {
        let mut used_after_kill = ra.used.clone();
        for ssa in killed.iter() {
            if ssa.file() == ra.file() {
                if let Some(r) = ra.try_get_reg(*ssa) {
                    used_after_kill.remove(usize::try_from(r).unwrap());
                }
            }
        }
        for v in &vec_dsts {
            if let Some(h) = v.hint_reg {
                if v.reg != h
                    && h + u32::from(v.comps) <= ra.num_regs
                    && RegAllocator::reg_range_is_unset(
                        &used_after_kill,
                        h,
                        v.comps,
                    )
                {
                    hint_free_after_kill = true;
                    break;
                }
            }
        }
    }

    let mut assigned_vec_dsts: Vec<(SSARef, u32)> =
        Vec::with_capacity(vec_dsts.len());

    if hint_free_after_kill {
        let mut vra = VecRegAllocator::new(ra);
        instr_remap_srcs_file(instr, &mut vra);
        vra.free_killed(killed);

        for vec_dst in vec_dsts.iter().rev() {
            let dst = &mut instr.dsts_mut()[vec_dst.dst_idx];
            let ssa_vec = dst.as_ssa().unwrap().clone();
            let reg_ref = vra.alloc_vector(&ssa_vec, vec_dst.hint_reg);
            *dst = reg_ref.into();
            assigned_vec_dsts.push((ssa_vec, reg_ref.base_idx()));
        }

        vra.finish(b_idx, ip, sum, phi_webs, pcopy);
    } else if vec_dsts_map_to_killed_srcs
        && !(could_trivially_allocate && trivial_matches_better_hint)
    {
        let mut vra = VecRegAllocator::new(ra);
        instr_remap_srcs_file(instr, &mut vra);

        for vec_dst in &mut vec_dsts {
            let src_vec = vec_dst.killed.as_ref().unwrap();
            vec_dst.reg = vra.try_get_vec_reg(src_vec).unwrap();
        }

        vra.free_killed(killed);

        for vec_dst in vec_dsts {
            let dst = &mut instr.dsts_mut()[vec_dst.dst_idx];
            let ssa_vec = dst.as_ssa().unwrap().clone();
            *dst = vra.assign_pin_vec_reg(&ssa_vec, vec_dst.reg).into();
            assigned_vec_dsts.push((ssa_vec, vec_dst.reg));
        }

        vra.finish(b_idx, ip, sum, phi_webs, pcopy);
    } else if could_trivially_allocate {
        let mut vra = VecRegAllocator::new(ra);
        for vec_dst in vec_dsts {
            let dst = &mut instr.dsts_mut()[vec_dst.dst_idx];
            let ssa_vec = dst.as_ssa().unwrap().clone();
            *dst = vra.assign_pin_vec_reg(&ssa_vec, vec_dst.reg).into();
            assigned_vec_dsts.push((ssa_vec, vec_dst.reg));
        }

        instr_remap_srcs_file(instr, &mut vra);
        vra.free_killed(killed);
        vra.finish(b_idx, ip, sum, phi_webs, pcopy);
    } else {
        let mut vra = VecRegAllocator::new(ra);
        instr_remap_srcs_file(instr, &mut vra);

        // Allocate vector destinations first so we have the most freedom.
        // Scalar destinations can fill in holes.
        for vec_dst in vec_dsts.iter().rev() {
            let dst = &mut instr.dsts_mut()[vec_dst.dst_idx];
            let ssa_vec = dst.as_ssa().unwrap().clone();
            let reg_ref = vra.alloc_vector(&ssa_vec, vec_dst.hint_reg);
            *dst = reg_ref.into();
            assigned_vec_dsts.push((ssa_vec, reg_ref.base_idx()));
        }

        vra.free_killed(killed);
        vra.finish(b_idx, ip, sum, phi_webs, pcopy);
    }

    for (ssa_vec, base_reg) in assigned_vec_dsts {
        for c in 0..ssa_vec.comps() {
            let ssa_val = ssa_vec[usize::from(c)];
            let reg = base_reg + u32::from(c);
            phi_webs.record_ssa_assigned(ssa_val, reg);
            reservations.reserve_vec_lanes_for_ssa(
                ra,
                ssa_val,
                reg,
                b_idx,
                ip,
                block_end_ip,
                sum,
                phi_webs,
            );
        }
    }

    instr_alloc_scalar_dsts_file(
        instr,
        b_idx,
        ip,
        block_end_ip,
        sum,
        phi_webs,
        reservations,
        ra,
    );
}

impl PerRegFile<RegAllocator> {
    pub fn assign_reg(&mut self, ssa: SSAValue, reg: RegRef) {
        assert!(reg.file() == ssa.file());
        assert!(reg.comps() == 1);
        self[ssa.file()].assign_reg(ssa, reg.base_idx());
    }

    pub fn free_killed(&mut self, killed: &KillSet) {
        for ssa in killed.iter() {
            self[ssa.file()].free_ssa(*ssa);
        }
    }
}

fn find_foldable_phi_copies<BL: BlockLiveness>(
    b: &BasicBlock,
    bl: &BL,
    has_single_succ: bool,
) -> FxHashSet<usize> {
    let mut foldable: FxHashSet<usize> = Default::default();
    if !has_single_succ {
        return foldable;
    }
    let Some(phi_srcs_ip) = b.phi_srcs_ip() else {
        return foldable;
    };

    let mut phi_src_ssas: FxHashSet<SSAValue> = Default::default();
    if let Op::PhiSrcs(op) = &b.instrs[phi_srcs_ip].op {
        for (_, src) in op.srcs.iter() {
            if let Some(ssa) = src_ssa_ref(src) {
                if ssa.len() == 1 {
                    phi_src_ssas.insert(ssa[0]);
                }
            }
        }
    }
    if phi_src_ssas.is_empty() {
        return foldable;
    }

    // Any SSA value used outside Op::PhiSrcs (or live-out of this block)
    // cannot be folded into Op::PhiSrcs.
    let mut used_elsewhere: FxHashSet<SSAValue> = Default::default();
    for (ip, instr) in b.instrs.iter().enumerate() {
        if ip == phi_srcs_ip {
            continue;
        }
        instr.for_each_ssa_use(|ssa| {
            used_elsewhere.insert(*ssa);
        });
    }

    // Walk backwards from phi_srcs_ip - 1 to 0, tracking which register files
    // are modified (or may experience vector evictions) by non-folded ops.
    let mut touched_files: PerRegFile<bool> = Default::default();
    for ip in (0..phi_srcs_ip).rev() {
        let instr = &b.instrs[ip];
        let mut is_foldable = false;

        if instr.pred.is_true() {
            if let Op::Copy(copy) = &instr.op {
                if copy.src.is_unmodified() {
                    if let Dst::SSA(dst_vec) = &copy.dst {
                        if dst_vec.comps() == 1 {
                            let dst_ssa = dst_vec[0];
                            if phi_src_ssas.contains(&dst_ssa)
                                && !bl.is_live_out(&dst_ssa)
                                && !used_elsewhere.contains(&dst_ssa)
                            {
                                let dst_file = dst_ssa.file();
                                is_foldable = match &copy.src.src_ref {
                                    SrcRef::Zero
                                    | SrcRef::Imm32(_)
                                    | SrcRef::CBuf(CBufRef {
                                        buf: CBuf::Binding(_),
                                        ..
                                    }) => matches!(
                                        dst_file,
                                        RegFile::GPR
                                            | RegFile::UGPR
                                            | RegFile::Mem
                                    ),
                                    SrcRef::True | SrcRef::False => matches!(
                                        dst_file,
                                        RegFile::Pred | RegFile::UPred
                                    ),
                                    SrcRef::SSA(src_vec)
                                        if src_vec.comps() == 1 =>
                                    {
                                        let src_file = src_vec[0].file();
                                        let valid_one_way = matches!(
                                            (dst_file, src_file),
                                            (RegFile::GPR, RegFile::UGPR)
                                                | (RegFile::Pred, RegFile::UPred)
                                        );
                                        valid_one_way
                                            && !touched_files[src_file]
                                    }
                                    _ => false,
                                };
                            }
                        }
                    }
                }
            }
        }

        if is_foldable {
            foldable.insert(ip);
        } else {
            for dst in instr.dsts() {
                match dst {
                    Dst::SSA(vec) => touched_files[vec.file()] = true,
                    Dst::Reg(reg) => touched_files[reg.file()] = true,
                    Dst::None => (),
                }
            }
            for src in instr.srcs() {
                if let Some(vec) = src_ssa_ref(src) {
                    if vec.len() > 1 {
                        touched_files[vec.file()] = true;
                    }
                }
            }
        }
    }

    foldable
}

fn select_pred_ra<'a, BL: BlockLiveness>(
    b_idx: usize,
    preds: &[usize],
    blocks: &'a [AssignRegsBlock],
    bl: &BL,
) -> Option<&'a PerRegFile<RegAllocator>> {
    let avail_preds: Vec<usize> =
        preds.iter().copied().filter(|&p| p < b_idx).collect();
    if avail_preds.is_empty() {
        return None;
    }
    if avail_preds.len() <= 2 {
        return Some(&blocks[avail_preds[0]].ra);
    }

    // For multi-way merges (3+ predecessors), pick the predecessor whose
    // live-in SSA register mapping agrees with the most other predecessors.
    let mut best: Option<(usize, usize)> = None;
    for &cand in &avail_preds {
        let mut score = 0_usize;
        for &other in &avail_preds {
            if other == cand {
                continue;
            }
            for (cand_ra, other_ra) in
                blocks[cand].ra.values().zip(blocks[other].ra.values())
            {
                for (ssa, reg) in &cand_ra.ssa_reg {
                    if bl.is_live_in(ssa)
                        && other_ra.try_get_reg(*ssa) == Some(*reg)
                    {
                        score += 1;
                    }
                }
            }
        }
        if best.is_none_or(|(_, bs)| score > bs) {
            best = Some((cand, score));
        }
    }
    Some(&blocks[best.unwrap().0].ra)
}

struct AssignRegsBlock {
    ra: PerRegFile<RegAllocator>,
    pcopy_tmp_gprs: u8,
    live_in: Vec<LiveValue>,
    phi_out: FxHashMap<Phi, SrcRef>,
}

impl AssignRegsBlock {
    fn new(num_regs: &PerRegFile<u32>, pcopy_tmp_gprs: u8) -> AssignRegsBlock {
        AssignRegsBlock {
            ra: PerRegFile::new_with(|file| {
                RegAllocator::new(file, num_regs[file])
            }),
            pcopy_tmp_gprs: pcopy_tmp_gprs,
            live_in: Vec::new(),
            phi_out: Default::default(),
        }
    }

    fn get_scalar(&self, ssa: SSAValue) -> RegRef {
        let ra = &self.ra[ssa.file()];
        let reg = ra.try_get_reg(ssa).expect("Unknown SSA value");
        RegRef::new(ssa.file(), reg, 1)
    }

    fn alloc_scalar(
        &mut self,
        b_idx: usize,
        ip: usize,
        block_end_ip: usize,
        sum: &SSAUseMap,
        phi_webs: &mut PhiWebs,
        ssa: SSAValue,
        reservations: &mut BlockReservations,
    ) -> RegRef {
        let ra = &mut self.ra[ssa.file()];
        let reg = ra.alloc_scalar(b_idx, ip, sum, phi_webs, ssa);
        reservations.reserve_vec_lanes_for_ssa(
            ra,
            ssa,
            reg,
            b_idx,
            ip,
            block_end_ip,
            sum,
            phi_webs,
        );
        RegRef::new(ssa.file(), reg, 1)
    }

    fn pin_vector(&mut self, reg: RegRef) {
        let ra = &mut self.ra[reg.file()];
        for c in 0..reg.comps() {
            ra.pin_reg(reg.comp(c).base_idx());
        }
    }

    fn try_coalesce(&mut self, ssa: SSAValue, src: &Src) -> bool {
        debug_assert!(src.is_unmodified());
        let SrcRef::Reg(src_reg) = src.src_ref else {
            return false;
        };
        debug_assert!(src_reg.comps() == 1);

        if src_reg.file() != ssa.file() {
            return false;
        }

        let ra = &mut self.ra[src_reg.file()];
        if ra.reg_is_used(src_reg.base_idx()) {
            return false;
        }

        ra.assign_reg(ssa, src_reg.base_idx());
        true
    }

    fn pcopy_tmp(&self) -> Option<RegRef> {
        if self.pcopy_tmp_gprs > 0 {
            Some(RegRef::new(
                RegFile::GPR,
                self.ra[RegFile::GPR].num_regs,
                self.pcopy_tmp_gprs,
            ))
        } else {
            None
        }
    }

    fn assign_phi_dsts(
        &mut self,
        op: &OpPhiDsts,
        b_idx: usize,
        ip: usize,
        block_end_ip: usize,
        preds: &[usize],
        prev_blocks: &[AssignRegsBlock],
        sum: &SSAUseMap,
        phi_webs: &mut PhiWebs,
        reservations: &mut BlockReservations,
    ) {
        struct PhiDstEntry {
            orig_idx: usize,
            phi: Phi,
            ssa: SSAValue,
            votes: Vec<(u32, u32)>,
        }

        let mut entries: Vec<PhiDstEntry> = Vec::with_capacity(op.dsts.len());
        for (orig_idx, (phi, dst)) in op.dsts.iter().enumerate() {
            let Dst::SSA(ssa_ref) = dst else {
                continue;
            };
            assert!(ssa_ref.comps() == 1);
            let ssa = ssa_ref[0];
            let file = ssa.file();
            let num_regs = self.ra[file].num_regs;

            let mut votes: Vec<(u32, u32)> = Vec::new();
            for &p_idx in preds {
                if p_idx >= b_idx {
                    continue;
                }
                if let Some(SrcRef::Reg(reg)) =
                    prev_blocks[p_idx].phi_out.get(phi)
                {
                    if reg.file() == file && reg.base_idx() < num_regs {
                        let r = reg.base_idx();
                        if let Some(entry) =
                            votes.iter_mut().find(|(vr, _)| *vr == r)
                        {
                            entry.1 += 1;
                        } else {
                            votes.push((r, 1));
                        }
                    }
                }
            }

            let fixed_hint =
                if let Some((_, _, SSAUse::FixedReg(r))) =
                    sum.find_use_after(ssa, b_idx, ip)
                {
                    Some(*r)
                } else {
                    None
                };

            votes.sort_by(|&(r_a, c_a), &(r_b, c_b)| {
                c_b.cmp(&c_a)
                    .then_with(|| {
                        (fixed_hint == Some(r_b))
                            .cmp(&(fixed_hint == Some(r_a)))
                    })
                    .then_with(|| r_a.cmp(&r_b))
            });

            entries.push(PhiDstEntry {
                orig_idx,
                phi: *phi,
                ssa,
                votes,
            });
        }

        let mut assigned: Vec<Option<RegRef>> = vec![None; entries.len()];

        // Pass 1a: Satisfy highest-vote predecessor matches first so a phi
        // that must fall back cannot steal another phi's matching register.
        let mut voted_order: Vec<usize> = (0..entries.len())
            .filter(|&i| !entries[i].votes.is_empty())
            .collect();
        voted_order
            .sort_by_key(|&i| (Reverse(entries[i].votes[0].1), entries[i].orig_idx));

        for &i in &voted_order {
            let ssa = entries[i].ssa;
            let reg = entries[i].votes[0].0;
            let ra = &mut self.ra[ssa.file()];
            if !ra.reg_is_used(reg) {
                ra.assign_reg(ssa, reg);
                assigned[i] = Some(RegRef::new(ssa.file(), reg, 1));
            }
        }

        // Pass 1b: Try secondary predecessor votes for any phi whose top vote
        // was already occupied.
        for &i in &voted_order {
            if assigned[i].is_some() {
                continue;
            }
            let ssa = entries[i].ssa;
            let ra = &mut self.ra[ssa.file()];
            for &(reg, _) in &entries[i].votes[1..] {
                if !ra.reg_is_used(reg) {
                    ra.assign_reg(ssa, reg);
                    assigned[i] = Some(RegRef::new(ssa.file(), reg, 1));
                    break;
                }
            }
        }

        // Pass 2: Allocate remaining phis with full PhiWeb / SSAUseMap heuristics.
        for (i, entry) in entries.iter().enumerate() {
            if assigned[i].is_none() {
                let reg = self.alloc_scalar(
                    b_idx,
                    ip,
                    block_end_ip,
                    sum,
                    phi_webs,
                    entry.ssa,
                    reservations,
                );
                assigned[i] = Some(reg);
            }
        }

        for (i, entry) in entries.iter().enumerate() {
            let reg = assigned[i].unwrap();
            phi_webs.record_phi_dst(entry.phi, entry.ssa, reg.base_idx());
            reservations.reserve_vec_lanes_for_ssa(
                &mut self.ra[entry.ssa.file()],
                entry.ssa,
                reg.base_idx(),
                b_idx,
                ip,
                block_end_ip,
                sum,
                phi_webs,
            );
            self.live_in.push(LiveValue {
                live_ref: LiveRef::Phi(entry.phi),
                reg_ref: reg,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn assign_regs_instr(
        &mut self,
        mut instr: Instr,
        b_idx: usize,
        ip: usize,
        block_end_ip: usize,
        preds: &[usize],
        prev_blocks: &[AssignRegsBlock],
        sum: &SSAUseMap,
        phi_webs: &mut PhiWebs,
        reservations: &mut BlockReservations,
        foldable_phi_copies: &FxHashSet<usize>,
        folded_phi_srcs: &mut FxHashMap<SSAValue, SrcRef>,
        srcs_killed: &KillSet,
        dsts_killed: &KillSet,
        pcopy: &mut OpParCopy,
    ) -> Option<Instr> {
        match &mut instr.op {
            Op::Undef(undef) => {
                if let Dst::SSA(ssa) = &undef.dst {
                    assert!(ssa.comps() == 1);
                    self.alloc_scalar(
                        b_idx,
                        ip,
                        block_end_ip,
                        sum,
                        phi_webs,
                        ssa[0],
                        reservations,
                    );
                }
                assert!(srcs_killed.is_empty());
                self.ra.free_killed(dsts_killed);
                None
            }
            Op::PhiSrcs(op) => {
                for (id, src) in op.srcs.iter() {
                    assert!(src.is_unmodified());
                    if let Some(ssa) = src_ssa_ref(src) {
                        assert!(ssa.len() == 1);
                        if let Some(folded) = folded_phi_srcs.get(&ssa[0]) {
                            self.phi_out.insert(*id, folded.clone());
                        } else {
                            let reg = self.get_scalar(ssa[0]);
                            self.phi_out.insert(*id, reg.into());
                        }
                    } else {
                        self.phi_out.insert(*id, src.src_ref.clone());
                    }
                }
                assert!(dsts_killed.is_empty());
                None
            }
            Op::PhiDsts(op) => {
                assert!(instr.pred.is_true());
                self.assign_phi_dsts(
                    op,
                    b_idx,
                    ip,
                    block_end_ip,
                    preds,
                    prev_blocks,
                    sum,
                    phi_webs,
                    reservations,
                );
                assert!(srcs_killed.is_empty());
                self.ra.free_killed(dsts_killed);
                None
            }
            Op::Break(op) => {
                for src in op.srcs_as_mut_slice() {
                    if let Some(ssa) = src_ssa_ref(src) {
                        assert!(ssa.len() == 1);
                        let reg = self.get_scalar(ssa[0]);
                        src_set_reg(src, reg);
                    }
                }

                self.ra.free_killed(srcs_killed);

                if let Dst::SSA(ssa) = &op.bar_out {
                    let reg = *op.bar_in.src_ref.as_reg().unwrap();
                    self.ra.assign_reg(ssa[0], reg);
                    phi_webs.record_ssa_assigned(ssa[0], reg.base_idx());
                    op.bar_out = reg.into();
                }

                self.ra.free_killed(dsts_killed);

                Some(instr)
            }
            Op::BSSy(op) => {
                for src in op.srcs_as_mut_slice() {
                    if let Some(ssa) = src_ssa_ref(src) {
                        assert!(ssa.len() == 1);
                        let reg = self.get_scalar(ssa[0]);
                        src_set_reg(src, reg);
                    }
                }

                self.ra.free_killed(srcs_killed);

                if let Dst::SSA(ssa) = &op.bar_out {
                    let reg = *op.bar_in.src_ref.as_reg().unwrap();
                    self.ra.assign_reg(ssa[0], reg);
                    phi_webs.record_ssa_assigned(ssa[0], reg.base_idx());
                    op.bar_out = reg.into();
                }

                self.ra.free_killed(dsts_killed);

                Some(instr)
            }
            Op::Copy(copy) => {
                if foldable_phi_copies.contains(&ip) {
                    let dst_ssa = copy.dst.as_ssa().unwrap()[0];
                    let resolved = if let Some(src_vec) = src_ssa_ref(&copy.src)
                    {
                        debug_assert!(src_vec.len() == 1);
                        let reg = self.get_scalar(src_vec[0]);
                        self.ra.free_killed(srcs_killed);
                        SrcRef::from(reg)
                    } else {
                        copy.src.src_ref.clone()
                    };
                    folded_phi_srcs.insert(dst_ssa, resolved);
                    return None;
                }

                if let Some(ssa) = src_ssa_ref(&copy.src) {
                    // This may be a Cbuf::BindlessSSA source so we need to
                    // support vectors because cbuf handles are vec2s. However,
                    // since we only have a single scalar destination, we can
                    // just allocate and free killed up-front.
                    let ra = &mut self.ra[ssa.file()];
                    let mut vra = VecRegAllocator::new(ra);
                    let reg = vra.collect_vector(ssa);
                    vra.free_killed(srcs_killed);
                    vra.finish(b_idx, ip, sum, phi_webs, pcopy);
                    src_set_reg(&mut copy.src, reg);
                }

                let mut del_copy = false;
                if let Dst::SSA(dst_vec) = &mut copy.dst {
                    debug_assert!(dst_vec.comps() == 1);
                    let dst_ssa = dst_vec[0];

                    if self.try_coalesce(dst_ssa, &copy.src) {
                        let reg = copy.src.src_ref.as_reg().unwrap().base_idx();
                        phi_webs.record_ssa_assigned(dst_ssa, reg);
                        reservations.reserve_vec_lanes_for_ssa(
                            &mut self.ra[dst_ssa.file()],
                            dst_ssa,
                            reg,
                            b_idx,
                            ip,
                            block_end_ip,
                            sum,
                            phi_webs,
                        );
                        del_copy = true;
                    } else {
                        copy.dst = self
                            .alloc_scalar(
                                b_idx,
                                ip,
                                block_end_ip,
                                sum,
                                phi_webs,
                                dst_ssa,
                                reservations,
                            )
                            .into();
                    }
                }

                self.ra.free_killed(dsts_killed);

                if del_copy { None } else { Some(instr) }
            }
            Op::Pin(_) | Op::Unpin(_) => {
                assert!(instr.pred.is_true());

                let (src, dst) = match &instr.op {
                    Op::Pin(pin) => (&pin.src, &pin.dst),
                    Op::Unpin(unpin) => (&unpin.src, &unpin.dst),
                    _ => unreachable!(),
                };

                // These basically act as a vector version of OpCopy except that
                // they only work on SSA values and we pin the destination if
                // it's OpPin.
                let src_vec = src.as_ssa().unwrap().clone();
                let dst_vec = dst.as_ssa().unwrap().clone();
                assert!(src_vec.comps() == dst_vec.comps());

                if srcs_killed.len() == src_vec.comps().into()
                    && src_vec.file() == dst_vec.file()
                {
                    let ra = &mut self.ra[src_vec.file()];
                    let mut vra = VecRegAllocator::new(ra);
                    let reg = vra.collect_vector(&src_vec);
                    vra.finish(b_idx, ip, sum, phi_webs, pcopy);
                    for c in 0..src_vec.comps() {
                        let c_reg = ra.free_ssa(src_vec[usize::from(c)]);
                        debug_assert!(c_reg == reg.comp(c).base_idx());
                        let dst_ssa = dst_vec[usize::from(c)];
                        ra.assign_reg(dst_ssa, c_reg);
                        phi_webs.record_ssa_assigned(dst_ssa, c_reg);
                        reservations.reserve_vec_lanes_for_ssa(
                            ra,
                            dst_ssa,
                            c_reg,
                            b_idx,
                            ip,
                            block_end_ip,
                            sum,
                            phi_webs,
                        );
                    }

                    if matches!(&instr.op, Op::Pin(_)) {
                        self.pin_vector(reg);
                    }
                    self.ra.free_killed(dsts_killed);

                    None
                } else {
                    // Otherwise, turn into a parallel copy
                    //
                    // We can always allocate the destination first in this
                    // case.
                    assert!(dst_vec.comps() > 1 || srcs_killed.is_empty());

                    let dst_ra = &mut self.ra[dst_vec.file()];
                    let hint_reg = find_vec_dst_hint(
                        &dst_vec, b_idx, ip, sum, phi_webs, dst_ra,
                    );
                    let mut vra = VecRegAllocator::new(dst_ra);
                    let dst_reg = vra.alloc_vector(&dst_vec, hint_reg);
                    vra.finish(b_idx, ip, sum, phi_webs, pcopy);

                    for c in 0..dst_vec.comps() {
                        let dst_ssa = dst_vec[usize::from(c)];
                        let c_reg = dst_reg.comp(c).base_idx();
                        phi_webs.record_ssa_assigned(dst_ssa, c_reg);
                        reservations.reserve_vec_lanes_for_ssa(
                            dst_ra,
                            dst_ssa,
                            c_reg,
                            b_idx,
                            ip,
                            block_end_ip,
                            sum,
                            phi_webs,
                        );
                    }

                    let mut pin_copy = OpParCopy::new();
                    for c in 0..dst_reg.comps() {
                        let src_reg = self.get_scalar(src_vec[usize::from(c)]);
                        pin_copy.push(dst_reg.comp(c).into(), src_reg.into());
                    }

                    if matches!(&instr.op, Op::Pin(_)) {
                        self.pin_vector(dst_reg);
                    }
                    self.ra.free_killed(srcs_killed);
                    self.ra.free_killed(dsts_killed);

                    Some(Instr::new(pin_copy))
                }
            }
            Op::ParCopy(pcopy) => {
                for (_, src) in pcopy.dsts_srcs.iter_mut() {
                    if let Some(src_vec) = src_ssa_ref(src) {
                        debug_assert!(src_vec.len() == 1);
                        let reg = self.get_scalar(src_vec[0]);
                        src_set_reg(src, reg);
                    }
                }

                self.ra.free_killed(srcs_killed);

                let mut fixed_targets: Vec<Option<(RegFile, u32)>> =
                    Vec::with_capacity(pcopy.dsts_srcs.len());
                for (dst, _) in pcopy.dsts_srcs.iter() {
                    let t = match dst {
                        Dst::SSA(dst_vec) => {
                            debug_assert!(dst_vec.comps() == 1);
                            let ssa = dst_vec[0];
                            phi_webs
                                .get_exact_phi_dst_reg(ssa)
                                .map(|r| (ssa.file(), r))
                        }
                        _ => None,
                    };
                    fixed_targets.push(t);
                }

                let mut assigned_ssas: Vec<(SSAValue, u32)> = Vec::new();

                // Step 1: Safe coalesce into free source register when doing so
                // matches (or doesn't conflict with) fixed phi_dst targets.
                let mut entry_idx = 0_usize;
                pcopy.dsts_srcs.retain(|dst, src| {
                    let cur_idx = entry_idx;
                    entry_idx += 1;
                    match dst {
                        Dst::None => false,
                        Dst::SSA(dst_vec) => {
                            debug_assert!(dst_vec.comps() == 1);
                            let dst_ssa = dst_vec[0];
                            if let SrcRef::Reg(src_reg) = src.src_ref {
                                if src_reg.file() == dst_ssa.file() {
                                    let r = src_reg.base_idx();
                                    let my_target = fixed_targets[cur_idx]
                                        .map(|(_, tr)| tr);
                                    let ok_for_me = my_target.is_none()
                                        || my_target == Some(r);
                                    let wanted_by_other = fixed_targets
                                        .iter()
                                        .enumerate()
                                        .any(|(j, t)| {
                                            j != cur_idx
                                                && *t == Some((dst_ssa.file(), r))
                                        });
                                    if ok_for_me
                                        && !wanted_by_other
                                        && self.try_coalesce(dst_ssa, src)
                                    {
                                        assigned_ssas.push((dst_ssa, r));
                                        return false;
                                    }
                                }
                            }
                            true
                        }
                        Dst::Reg(_) => true,
                    }
                });

                // Step 2: Assign remaining SSA dsts directly into their free
                // preferred PhiWeb / fixed phi_dst register.
                for (dst, _) in pcopy.dsts_srcs.iter_mut() {
                    if let Dst::SSA(dst_vec) = dst {
                        debug_assert!(dst_vec.comps() == 1);
                        let dst_ssa = dst_vec[0];
                        if let Some(pref) = phi_webs.get_preferred_reg(dst_ssa) {
                            let ra = &mut self.ra[dst_ssa.file()];
                            if pref < ra.num_regs && !ra.reg_is_used(pref) {
                                ra.assign_reg(dst_ssa, pref);
                                assigned_ssas.push((dst_ssa, pref));
                                *dst =
                                    RegRef::new(dst_ssa.file(), pref, 1).into();
                            }
                        }
                    }
                }

                // Drop any entry where Step 2 placed dst into src's register.
                pcopy.dsts_srcs.retain(|dst, src| {
                    if let (Dst::Reg(dst_reg), SrcRef::Reg(src_reg)) =
                        (dst, &src.src_ref)
                    {
                        dst_reg != src_reg
                    } else {
                        true
                    }
                });

                // Step 3: Fallback coalesce any remaining SSA dst into a still-
                // free source register.
                pcopy.dsts_srcs.retain(|dst, src| match dst {
                    Dst::SSA(dst_vec) => {
                        debug_assert!(dst_vec.comps() == 1);
                        let dst_ssa = dst_vec[0];
                        if self.try_coalesce(dst_ssa, src) {
                            let r = src.src_ref.as_reg().unwrap().base_idx();
                            assigned_ssas.push((dst_ssa, r));
                            false
                        } else {
                            true
                        }
                    }
                    _ => true,
                });

                // Step 4: Allocate any remaining SSA destinations normally.
                for (dst, _) in pcopy.dsts_srcs.iter_mut() {
                    if let Dst::SSA(dst_vec) = dst {
                        debug_assert!(dst_vec.comps() == 1);
                        let dst_ssa = dst_vec[0];
                        let reg = self.alloc_scalar(
                            b_idx,
                            ip,
                            block_end_ip,
                            sum,
                            phi_webs,
                            dst_ssa,
                            reservations,
                        );
                        assigned_ssas.push((dst_ssa, reg.base_idx()));
                        *dst = reg.into();
                    }
                }

                for (ssa, reg) in assigned_ssas {
                    phi_webs.record_ssa_assigned(ssa, reg);
                    reservations.reserve_vec_lanes_for_ssa(
                        &mut self.ra[ssa.file()],
                        ssa,
                        reg,
                        b_idx,
                        ip,
                        block_end_ip,
                        sum,
                        phi_webs,
                    );
                }

                self.ra.free_killed(dsts_killed);

                pcopy.tmp = self.pcopy_tmp();
                if pcopy.is_empty() { None } else { Some(instr) }
            }
            Op::RegOut(out) => {
                for src in out.srcs.iter_mut() {
                    if let Some(src_vec) = src_ssa_ref(src) {
                        debug_assert!(src_vec.len() == 1);
                        let reg = self.get_scalar(src_vec[0]);
                        src_set_reg(src, reg);
                    }
                }

                self.ra.free_killed(srcs_killed);
                assert!(dsts_killed.is_empty());

                // This should be the last instruction and its sources should
                // be the last free GPRs.
                debug_assert!(self.ra[RegFile::GPR].num_regs_used() == 0);

                for (i, src) in out.srcs.iter().enumerate() {
                    let reg = u32::try_from(i).unwrap();
                    let dst = RegRef::new(RegFile::GPR, reg, 1);
                    pcopy.push(dst.into(), src.clone());
                }

                None
            }
            _ => {
                for file in self.ra.values_mut() {
                    instr_assign_regs_file(
                        &mut instr,
                        b_idx,
                        ip,
                        block_end_ip,
                        sum,
                        phi_webs,
                        reservations,
                        srcs_killed,
                        pcopy,
                        file,
                    );
                }
                self.ra.free_killed(dsts_killed);
                Some(instr)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn first_pass<BL: BlockLiveness>(
        &mut self,
        b_idx: usize,
        b: &mut BasicBlock,
        bl: &BL,
        preds: &[usize],
        has_single_succ: bool,
        prev_blocks: &[AssignRegsBlock],
        pred_ra: Option<&PerRegFile<RegAllocator>>,
        sum: &SSAUseMap,
        phi_webs: &mut PhiWebs,
    ) {
        let block_end_ip = b.instrs.len();
        let foldable_phi_copies =
            find_foldable_phi_copies(b, bl, has_single_succ);
        let mut folded_phi_srcs: FxHashMap<SSAValue, SrcRef> =
            Default::default();
        let mut reservations = BlockReservations::new();

        // Track self-loop phis (defined by Op::PhiDsts and fed by Op::PhiSrcs
        // in this same block) so we can reserve their target register right
        // after Op::PhiDsts assigns it.
        let mut self_loop_phi_defs: Vec<(Phi, SSAValue, usize)> = Vec::new();
        if let (Some(phi_dsts), Some(phi_srcs)) = (b.phi_dsts(), b.phi_srcs()) {
            let dst_phis: FxHashSet<Phi> =
                phi_dsts.dsts.iter().map(|(p, _)| *p).collect();
            let mut phi_src_targets: FxHashMap<SSAValue, Vec<Phi>> =
                Default::default();
            for (phi, src) in phi_srcs.srcs.iter() {
                if dst_phis.contains(phi) {
                    if let Some(ssa) = src_ssa_ref(src) {
                        if ssa.len() == 1 {
                            phi_src_targets
                                .entry(ssa[0])
                                .or_default()
                                .push(*phi);
                        }
                    }
                }
            }
            if !phi_src_targets.is_empty() {
                for (def_ip, instr) in b.instrs.iter().enumerate() {
                    if foldable_phi_copies.contains(&def_ip)
                        || matches!(instr.op, Op::PhiDsts(_))
                    {
                        continue;
                    }
                    for dst in instr.dsts() {
                        if let Dst::SSA(vec) = dst {
                            for &ssa in vec.iter() {
                                if let Some(phis) = phi_src_targets.get(&ssa) {
                                    for &phi in phis {
                                        self_loop_phi_defs
                                            .push((phi, ssa, def_ip));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Populate live in from the register file we're handed.  We'll add more
        // live in when we process the OpPhiDst, if any.
        if let Some(pred_ra) = pred_ra {
            for (raf, pred_raf) in self.ra.values_mut().zip(pred_ra.values()) {
                for (ssa, reg) in &pred_raf.ssa_reg {
                    if bl.is_live_in(ssa) {
                        raf.assign_reg(*ssa, *reg);
                        if pred_raf.reg_is_pinned(*reg) {
                            raf.pin_reg(*reg);
                        }
                        phi_webs.record_ssa_assigned(*ssa, *reg);
                        reservations.reserve_vec_lanes_for_ssa(
                            raf,
                            *ssa,
                            *reg,
                            b_idx,
                            0,
                            block_end_ip,
                            sum,
                            phi_webs,
                        );
                        self.live_in.push(LiveValue {
                            live_ref: LiveRef::SSA(*ssa),
                            reg_ref: RegRef::new(raf.file(), *reg, 1),
                        });
                    }
                }
            }
        }

        // Soft-reserve known PhiWeb / FixedReg target registers for upcoming
        // definitions in this block so unrelated temporaries don't steal them.
        for (def_ip, instr) in b.instrs.iter().enumerate() {
            if foldable_phi_copies.contains(&def_ip)
                || matches!(instr.op, Op::PhiDsts(_))
            {
                continue;
            }
            for dst in instr.dsts() {
                if let Dst::SSA(ssa_ref) = dst {
                    if ssa_ref.comps() == 1 {
                        let ssa = ssa_ref[0];
                        let pref =
                            phi_webs.get_preferred_reg(ssa).or_else(|| {
                                if let Some((_, _, SSAUse::FixedReg(r))) =
                                    sum.find_use_after(ssa, b_idx, def_ip)
                                {
                                    Some(*r)
                                } else {
                                    None
                                }
                            });
                        if let Some(target_reg) = pref {
                            reservations.reserve_until(
                                &mut self.ra[ssa.file()],
                                target_reg,
                                1,
                                def_ip,
                            );
                        }
                    } else {
                        let hint = find_vec_dst_hint(
                            ssa_ref,
                            b_idx,
                            def_ip,
                            sum,
                            phi_webs,
                            &self.ra[ssa_ref.file()],
                        );
                        if let Some(base_reg) = hint {
                            reservations.reserve_until(
                                &mut self.ra[ssa_ref.file()],
                                base_reg,
                                ssa_ref.comps(),
                                def_ip,
                            );
                        }
                    }
                }
            }
        }

        let mut instrs = Vec::new();
        let mut srcs_killed = KillSet::new();
        let mut dsts_killed = KillSet::new();

        for (ip, instr) in b.instrs.drain(..).enumerate() {
            let is_phi_dsts = matches!(instr.op, Op::PhiDsts(_));

            // Build up the kill set
            srcs_killed.clear();
            if let PredRef::SSA(ssa) = &instr.pred.pred_ref {
                if !bl.is_live_after_ip(ssa, ip) {
                    srcs_killed.insert(*ssa);
                }
            }
            for src in instr.srcs() {
                for ssa in src.iter_ssa() {
                    if !bl.is_live_after_ip(ssa, ip) {
                        srcs_killed.insert(*ssa);
                    }
                }
            }

            dsts_killed.clear();
            for dst in instr.dsts() {
                if let Dst::SSA(vec) = dst {
                    for ssa in vec.iter() {
                        if !bl.is_live_after_ip(ssa, ip) {
                            dsts_killed.insert(*ssa);
                        }
                    }
                }
            }

            let mut pcopy = OpParCopy::new();
            pcopy.tmp = self.pcopy_tmp();

            let instr = self.assign_regs_instr(
                instr,
                b_idx,
                ip,
                block_end_ip,
                preds,
                prev_blocks,
                sum,
                phi_webs,
                &mut reservations,
                &foldable_phi_copies,
                &mut folded_phi_srcs,
                &srcs_killed,
                &dsts_killed,
                &mut pcopy,
            );

            if is_phi_dsts && !self_loop_phi_defs.is_empty() {
                for &(phi, src_ssa, def_ip) in &self_loop_phi_defs {
                    if def_ip > ip {
                        if let Some(&reg) = phi_webs.phi_dst_regs.get(&phi) {
                            reservations.reserve_until(
                                &mut self.ra[src_ssa.file()],
                                reg,
                                1,
                                def_ip,
                            );
                        }
                    }
                }
            }

            reservations.expire_at(&mut self.ra, ip);

            if !pcopy.is_empty() {
                if DEBUG.annotate() {
                    instrs.push(Instr::new(OpAnnotate {
                        annotation: "generated by assign_regs".into(),
                    }));
                }
                if !b.uniform {
                    for dst in pcopy.dsts_as_slice() {
                        if let Dst::Reg(reg) = dst {
                            assert!(!reg.is_uniform());
                        }
                    }
                }
                instrs.push(Instr::new(pcopy));
            }

            if let Some(instr) = instr {
                instrs.push(instr);
            }
        }

        // Clear block-local reservations before storing this block's RA state
        for ra in self.ra.values_mut() {
            ra.clear_reservations();
        }

        // Sort live-in to maintain determinism
        self.live_in.sort();

        b.instrs = instrs;
    }

    fn second_pass(&self, target: &AssignRegsBlock, b: &mut BasicBlock) {
        let mut pcopy = OpParCopy::new();
        pcopy.tmp = self.pcopy_tmp();

        for lv in &target.live_in {
            let src = match lv.live_ref {
                LiveRef::SSA(ssa) => SrcRef::from(self.get_scalar(ssa)),
                LiveRef::Phi(phi) => self.phi_out.get(&phi).unwrap().clone(),
            };
            let dst = lv.reg_ref;
            if let SrcRef::Reg(src_reg) = src {
                if dst == src_reg {
                    continue;
                }
            }
            pcopy.push(dst.into(), src.into());
        }

        if !pcopy.is_empty() {
            let ann = OpAnnotate {
                annotation: "generated by assign_regs".into(),
            };
            if b.branch().is_some() {
                b.instrs.insert(b.instrs.len() - 1, Instr::new(ann));
                b.instrs.insert(b.instrs.len() - 1, Instr::new(pcopy));
            } else {
                b.instrs.push(Instr::new(ann));
                b.instrs.push(Instr::new(pcopy));
            }
        }
    }
}

impl Shader<'_> {
    pub fn assign_regs(&mut self) {
        assert!(self.functions.len() == 1);
        let f = &mut self.functions[0];

        // Convert to CSSA before we spill or assign registers
        f.convert_to_cssa();

        let mut live = SimpleLiveness::for_function(f);
        let mut max_live = live.calc_max_live(f);

        // We want at least one temporary GPR reserved for parallel copies.
        let mut tmp_gprs = 1_u8;

        let spill_files =
            [RegFile::UPred, RegFile::Pred, RegFile::UGPR, RegFile::Bar];
        for file in spill_files {
            let num_regs = self.sm.num_regs(file);
            if max_live[file] > num_regs {
                f.spill_values(file, num_regs, &mut self.info);

                // Re-calculate liveness after we spill
                live = SimpleLiveness::for_function(f);
                max_live = live.calc_max_live(f);

                if file == RegFile::Bar {
                    tmp_gprs = max(tmp_gprs, 2);
                }
            }
        }

        // An instruction can have at most 4 vector sources/destinations.  In
        // order to ensure we always succeed at allocation, regardless of
        // arbitrary choices, we need at least 16 GPRs.
        let mut gpr_limit = max(max_live[RegFile::GPR], 16);
        let mut total_gprs = gpr_limit + u32::from(tmp_gprs);

        let mut max_gprs = self.sm.num_regs(RegFile::GPR);

        if DEBUG.spill() {
            // To test spilling, reduce the number of registers to the minimum
            // practical for RA.  We need at least 16 registers to satisfy RA
            // constraints for texture ops.
            max_gprs = 16;

            // OpRegOut can use arbitrarily many GPRs
            for b in &f.blocks {
                for instr in b.instrs.iter().rev() {
                    match &instr.op {
                        Op::Exit(_) => (),
                        Op::RegOut(op) => {
                            let out_gprs =
                                u32::try_from(op.srcs.len()).unwrap();
                            max_gprs = max(max_gprs, out_gprs);
                        }
                        _ => break,
                    }
                }
            }

            // and another 2 for parallel copy
            max_gprs += 2;
        }

        let hw_reserved_gprs = self.sm.hw_reserved_gprs();
        if let ShaderStageInfo::Compute(cs_info) = &self.info.stage {
            max_gprs = min(
                max_gprs,
                gpr_limit_from_local_size(&cs_info.local_size)
                    - hw_reserved_gprs,
            );
        }
        if let Some((env_cap, upper)) =
            crate::opt_instr_sched_prepass::stage_gpr_occupancy_cap(
                self.sm,
                &self.info.stage,
            )
        {
            if total_gprs + hw_reserved_gprs > env_cap
                && total_gprs + hw_reserved_gprs <= upper
            {
                max_gprs = min(max_gprs, env_cap - hw_reserved_gprs);
            }
        }

        if total_gprs > max_gprs {
            // If we're spilling GPRs, we need to reserve 2 GPRs for OpParCopy
            // lowering because it needs to be able lower Mem copies which
            // require a temporary
            tmp_gprs = max(tmp_gprs, 2);
            total_gprs = max_gprs;
            gpr_limit = total_gprs - u32::from(tmp_gprs);

            f.spill_values(RegFile::GPR, gpr_limit, &mut self.info);

            // Re-calculate liveness one last time
            live = SimpleLiveness::for_function(f);
        } else {
            // GPRs are allocated in multiple of 8. That means we can give RA a
            // bit more freedom by making gprs up until the next multiple
            // available.
            let next_multiple_gprs = (total_gprs + hw_reserved_gprs)
                .next_multiple_of(8)
                - hw_reserved_gprs;
            let free_gprs = next_multiple_gprs.min(max_gprs) - total_gprs;

            total_gprs += free_gprs;
            gpr_limit += free_gprs;
        }

        self.info.num_gprs = total_gprs.try_into().unwrap();

        let limit = PerRegFile::new_with(|file| {
            if file == RegFile::GPR {
                gpr_limit
            } else {
                self.sm.num_regs(file)
            }
        });

        let sum = SSAUseMap::for_function(f);
        let mut phi_webs = PhiWebs::new(f, &sum);

        let mut blocks: Vec<AssignRegsBlock> = Vec::new();
        for b_idx in 0..f.blocks.len() {
            let preds: Vec<usize> = f.blocks.pred_indices(b_idx).to_vec();
            let has_single_succ = f.blocks.succ_indices(b_idx).len() == 1;
            let bl = live.block_live(b_idx);
            let pred_ra = select_pred_ra(b_idx, &preds, &blocks, bl);

            let mut arb = AssignRegsBlock::new(&limit, tmp_gprs);
            arb.first_pass(
                b_idx,
                &mut f.blocks[b_idx],
                bl,
                &preds,
                has_single_succ,
                &blocks,
                pred_ra,
                &sum,
                &mut phi_webs,
            );

            assert!(blocks.len() == b_idx);
            blocks.push(arb);
        }

        for b_idx in 0..f.blocks.len() {
            let arb = &blocks[b_idx];

            #[allow(clippy::unnecessary_to_owned)]
            for sb_idx in f.blocks.succ_indices(b_idx).to_vec() {
                arb.second_pass(&blocks[sb_idx], &mut f.blocks[b_idx]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compiler::cfg::CFGBuilder;

    fn make_test_shader<'a>(sm: &'a ShaderModelInfo, f: Function) -> Shader<'a> {
        let info = ShaderInfo {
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
                local_size: [32, 1, 1],
                smem_size: 0,
            }),
            io: ShaderIoInfo::None,
        };
        Shader {
            sm,
            info,
            functions: vec![f],
        }
    }

    fn fadd_instr(dst: SSAValue, a: Src, b: Src) -> Instr {
        Instr::new(OpFAdd {
            dst: dst.into(),
            srcs: [a, b],
            saturate: false,
            rnd_mode: FRndMode::NearestEven,
            ftz: true,
        })
    }

    fn count_gpr_reg_to_reg_movs(b: &BasicBlock) -> usize {
        b.instrs
            .iter()
            .filter(|i| {
                if let Op::Mov(mov) = &i.op {
                    matches!(mov.dst, Dst::Reg(d) if d.file() == RegFile::GPR)
                        && matches!(mov.src.src_ref, SrcRef::Reg(s) if s.file() == RegFile::GPR)
                } else {
                    false
                }
            })
            .count()
    }

    fn count_all_movs(b: &BasicBlock) -> usize {
        b.instrs
            .iter()
            .filter(|i| matches!(i.op, Op::Mov(_)))
            .count()
    }

    #[test]
    fn collect_vector_in_place_reduces_moves_for_partial_vec4() {
        let mut alloc = SSAValueAllocator::new();
        let v0 = alloc.alloc(RegFile::GPR);
        let v1 = alloc.alloc(RegFile::GPR);
        let v2 = alloc.alloc(RegFile::GPR);
        let v3 = alloc.alloc(RegFile::GPR);

        let mut ra = RegAllocator::new(RegFile::GPR, 32);
        ra.assign_reg(v0, 4);
        ra.assign_reg(v1, 5);
        ra.assign_reg(v2, 6);
        ra.assign_reg(v3, 12);

        let sum = SSAUseMap {
            ssa_map: Default::default(),
        };
        let mut phi_webs = PhiWebs {
            uf: UnionFind::new(),
            in_web: Default::default(),
            assignments: Default::default(),
            phi_dst_regs: Default::default(),
            ssa_to_phis: Default::default(),
            web_dst_use: Default::default(),
        };

        let mut pcopy = OpParCopy::new();
        {
            let mut vra = VecRegAllocator::new(&mut ra);
            let reg = vra.collect_vector(&[v0, v1, v2, v3]);
            vra.finish(0, 0, &sum, &mut phi_webs, &mut pcopy);
            assert!(reg == RegRef::new(RegFile::GPR, 4, 4), "got {reg}");
        }
        // Only 1 move (R7 = R12), not 4 moves to unused R8..R11!
        assert_eq!(pcopy.dsts_srcs.len(), 1);
        let (dst0, src0) = pcopy.dsts_srcs.iter().next().unwrap();
        assert!(*dst0.as_reg().unwrap() == RegRef::new(RegFile::GPR, 7, 1));
        assert!(
            *src0.src_ref.as_reg().unwrap()
                == RegRef::new(RegFile::GPR, 12, 1)
        );

        // Also check that a 2-cycle [R5, R4] prefers unused range (2 moves)
        // over in-place swap (3 moves).
        let mut ra2 = RegAllocator::new(RegFile::GPR, 32);
        let a = alloc.alloc(RegFile::GPR);
        let b = alloc.alloc(RegFile::GPR);
        ra2.assign_reg(a, 5);
        ra2.assign_reg(b, 4);
        let mut pcopy2 = OpParCopy::new();
        {
            let mut vra = VecRegAllocator::new(&mut ra2);
            let reg = vra.collect_vector(&[a, b]);
            vra.finish(0, 0, &sum, &mut phi_webs, &mut pcopy2);
            assert!(reg == RegRef::new(RegFile::GPR, 0, 2), "got {reg}");
        }
        assert_eq!(pcopy2.dsts_srcs.len(), 2);
    }

    #[test]
    fn folds_zero_and_ugpr_phi_copies_without_double_mov() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let mut ssa = SSAValueAllocator::new();
        let mut phis = PhiAllocator::new();
        let mut labels = LabelAllocator::new();

        let cond = ssa.alloc(RegFile::Pred);
        let base = ssa.alloc(RegFile::GPR);
        let uval = ssa.alloc(RegFile::UGPR);

        let a0 = ssa.alloc(RegFile::GPR);
        let a1 = ssa.alloc(RegFile::GPR);
        let a2 = ssa.alloc(RegFile::GPR);
        let a3 = ssa.alloc(RegFile::GPR);

        let p0 = phis.alloc();
        let p1 = phis.alloc();
        let p2 = phis.alloc();
        let p3 = phis.alloc();

        let d0 = ssa.alloc(RegFile::GPR);
        let d1 = ssa.alloc(RegFile::GPR);
        let d2 = ssa.alloc(RegFile::GPR);
        let d3 = ssa.alloc(RegFile::GPR);

        let lbl0 = labels.alloc();
        let lbl_then = labels.alloc();
        let lbl_else = labels.alloc();
        let lbl_merge = labels.alloc();

        let mut phi_srcs_then = OpPhiSrcs::new();
        phi_srcs_then.srcs.push(p0, a0.into());
        phi_srcs_then.srcs.push(p1, a1.into());
        phi_srcs_then.srcs.push(p2, a2.into());
        phi_srcs_then.srcs.push(p3, a3.into());

        let mut phi_srcs_else = OpPhiSrcs::new();
        phi_srcs_else.srcs.push(p0, Src::ZERO);
        phi_srcs_else.srcs.push(p1, Src::ZERO);
        phi_srcs_else.srcs.push(p2, Src::ZERO);
        phi_srcs_else.srcs.push(p3, uval.into());

        let mut phi_dsts = OpPhiDsts::new();
        phi_dsts.dsts.push(p0, d0.into());
        phi_dsts.dsts.push(p1, d1.into());
        phi_dsts.dsts.push(p2, d2.into());
        phi_dsts.dsts.push(p3, d3.into());

        let mut cfg = CFGBuilder::<_, _, FxBuildHasher>::new();
        cfg.add_node(
            0usize,
            BasicBlock {
                label: lbl0,
                uniform: true,
                instrs: vec![
                    Instr::new(OpUndef { dst: cond.into() }),
                    Instr::new(OpUndef { dst: base.into() }),
                    Instr::new(OpUndef { dst: uval.into() }),
                    Instr::new(OpBra {
                        target: lbl_else,
                        cond: cond.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            1usize,
            BasicBlock {
                label: lbl_then,
                uniform: false,
                instrs: vec![
                    fadd_instr(a3, base.into(), 0x40800000u32.into()),
                    fadd_instr(a2, base.into(), 0x40400000u32.into()),
                    fadd_instr(a1, base.into(), 0x40000000u32.into()),
                    fadd_instr(a0, base.into(), 0x3f800000u32.into()),
                    Instr::new(phi_srcs_then),
                    Instr::new(OpBra {
                        target: lbl_merge,
                        cond: true.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            2usize,
            BasicBlock {
                label: lbl_else,
                uniform: false,
                instrs: vec![
                    Instr::new(phi_srcs_else),
                    Instr::new(OpBra {
                        target: lbl_merge,
                        cond: true.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            3usize,
            BasicBlock {
                label: lbl_merge,
                uniform: true,
                instrs: vec![
                    Instr::new(phi_dsts),
                    Instr::new(OpRegOut {
                        srcs: vec![d0.into(), d1.into(), d2.into(), d3.into()],
                    }),
                    Instr::new(OpExit {}),
                ],
            },
        );
        cfg.add_edge(0, 1);
        cfg.add_edge(0, 2);
        cfg.add_edge(1, 3);
        cfg.add_edge(2, 3);

        let f = Function {
            ssa_alloc: ssa,
            phi_alloc: phis,
            blocks: cfg.as_cfg(true),
        };
        let mut s = make_test_shader(&sm, f);
        s.assign_regs();
        s.lower_par_copies();
        s.lower_copy_swap();

        let total_r2r: usize = s.functions[0]
            .blocks
            .iter()
            .map(|b| count_gpr_reg_to_reg_movs(b))
            .sum();
        let total_movs: usize = s.functions[0]
            .blocks
            .iter()
            .map(|b| count_all_movs(b))
            .sum();

        // Zero GPR-to-GPR MOVs anywhere in the diamond!
        // Only the 4 unavoidable else-branch materializations (3x RZ + 1x UR).
        assert_eq!(total_r2r, 0);
        assert_eq!(total_movs, 4);
    }

    #[test]
    fn anti_stealing_preserves_vec4_lanes_across_intervening_temps() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let mut ssa = SSAValueAllocator::new();
        let mut labels = LabelAllocator::new();

        let base = ssa.alloc(RegFile::GPR);
        let addr = ssa.alloc_vec(RegFile::GPR, 2);
        let v0 = ssa.alloc(RegFile::GPR);
        let t0 = ssa.alloc(RegFile::GPR);
        let t1 = ssa.alloc(RegFile::GPR);
        let t2 = ssa.alloc(RegFile::GPR);
        let v1 = ssa.alloc(RegFile::GPR);
        let v2 = ssa.alloc(RegFile::GPR);
        let v3 = ssa.alloc(RegFile::GPR);
        let out0 = ssa.alloc(RegFile::GPR);

        let access = MemAccess {
            mem_type: MemType::B128,
            space: MemSpace::Global(MemAddrType::A64),
            order: MemOrder::Strong(MemScope::GPU),
            eviction_priority: MemEvictionPriority::Normal,
        };

        let mut cfg = CFGBuilder::<_, _, FxBuildHasher>::new();
        cfg.add_node(
            0usize,
            BasicBlock {
                label: labels.alloc(),
                uniform: true,
                instrs: vec![
                    Instr::new(OpUndef { dst: base.into() }),
                    Instr::new(OpUndef {
                        dst: addr[0].into(),
                    }),
                    Instr::new(OpUndef {
                        dst: addr[1].into(),
                    }),
                    fadd_instr(v0, base.into(), 0x3f800000u32.into()),
                    // Intervening live temps that previously stole v1..v3 slots
                    fadd_instr(t0, base.into(), 0x40000000u32.into()),
                    fadd_instr(t1, t0.into(), 0x40400000u32.into()),
                    fadd_instr(t2, t1.into(), 0x40800000u32.into()),
                    fadd_instr(v1, t0.into(), 0x3f800000u32.into()),
                    fadd_instr(v2, t1.into(), 0x3f800000u32.into()),
                    fadd_instr(v3, t2.into(), 0x3f800000u32.into()),
                    Instr::new(OpSt {
                        addr: addr.into(),
                        data: SSARef::new(&[v0, v1, v2, v3]).into(),
                        uniform_addr: Src::ZERO,
                        offset: 0,
                        stride: OffsetStride::X1,
                        access,
                    }),
                    // Keep t0, t1, t2 live past v1..v3 definitions
                    fadd_instr(out0, t0.into(), t2.into()),
                    Instr::new(OpRegOut {
                        srcs: vec![out0.into()],
                    }),
                    Instr::new(OpExit {}),
                ],
            },
        );

        let f = Function {
            ssa_alloc: ssa,
            phi_alloc: PhiAllocator::new(),
            blocks: cfg.as_cfg(true),
        };
        let mut s = make_test_shader(&sm, f);
        s.assign_regs();
        s.lower_par_copies();
        s.lower_copy_swap();

        assert_eq!(count_gpr_reg_to_reg_movs(&s.functions[0].blocks[0]), 0);
    }

    #[test]
    fn loop_backedge_coalescing_and_anti_stealing_zero_movs() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let mut ssa = SSAValueAllocator::new();
        let mut phis = PhiAllocator::new();
        let mut labels = LabelAllocator::new();

        let cond = ssa.alloc(RegFile::Pred);
        let init_a = ssa.alloc(RegFile::GPR);
        let init_b = ssa.alloc(RegFile::GPR);
        let k = ssa.alloc(RegFile::GPR);

        let p_a = phis.alloc();
        let p_b = phis.alloc();
        let loop_a = ssa.alloc(RegFile::GPR);
        let loop_b = ssa.alloc(RegFile::GPR);

        let tmp1 = ssa.alloc(RegFile::GPR);
        let tmp2 = ssa.alloc(RegFile::GPR);
        let tmp3 = ssa.alloc(RegFile::GPR);
        let next_a = ssa.alloc(RegFile::GPR);
        let next_b = ssa.alloc(RegFile::GPR);
        let final_out = ssa.alloc(RegFile::GPR);

        let lbl_pre = labels.alloc();
        let lbl_hdr = labels.alloc();
        let lbl_body = labels.alloc();
        let lbl_exit = labels.alloc();

        let mut pre_phi = OpPhiSrcs::new();
        pre_phi.srcs.push(p_a, init_a.into());
        pre_phi.srcs.push(p_b, init_b.into());

        let mut hdr_phi = OpPhiDsts::new();
        hdr_phi.dsts.push(p_a, loop_a.into());
        hdr_phi.dsts.push(p_b, loop_b.into());

        let mut body_phi = OpPhiSrcs::new();
        body_phi.srcs.push(p_a, next_a.into());
        body_phi.srcs.push(p_b, next_b.into());

        let mut cfg = CFGBuilder::<_, _, FxBuildHasher>::new();
        cfg.add_node(
            0usize,
            BasicBlock {
                label: lbl_pre,
                uniform: true,
                instrs: vec![
                    Instr::new(OpUndef { dst: cond.into() }),
                    Instr::new(OpUndef { dst: k.into() }),
                    fadd_instr(init_a, k.into(), 0x3f800000u32.into()),
                    fadd_instr(init_b, k.into(), 0x40000000u32.into()),
                    Instr::new(pre_phi),
                    Instr::new(OpBra {
                        target: lbl_hdr,
                        cond: true.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            1usize,
            BasicBlock {
                label: lbl_hdr,
                uniform: true,
                instrs: vec![
                    Instr::new(hdr_phi),
                    Instr::new(OpBra {
                        target: lbl_exit,
                        cond: cond.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            2usize,
            BasicBlock {
                label: lbl_body,
                uniform: true,
                instrs: vec![
                    // Kill loop_a and loop_b early, then allocate temps before
                    // defining next_a and next_b!
                    fadd_instr(tmp1, loop_a.into(), k.into()),
                    fadd_instr(tmp2, loop_b.into(), k.into()),
                    fadd_instr(tmp3, tmp1.into(), tmp2.into()),
                    fadd_instr(next_a, tmp3.into(), tmp1.into()),
                    fadd_instr(next_b, tmp3.into(), tmp2.into()),
                    Instr::new(body_phi),
                    Instr::new(OpBra {
                        target: lbl_hdr,
                        cond: true.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            3usize,
            BasicBlock {
                label: lbl_exit,
                uniform: true,
                instrs: vec![
                    fadd_instr(final_out, loop_a.into(), loop_b.into()),
                    Instr::new(OpRegOut {
                        srcs: vec![final_out.into()],
                    }),
                    Instr::new(OpExit {}),
                ],
            },
        );
        cfg.add_edge(0, 1);
        cfg.add_edge(1, 2);
        cfg.add_edge(1, 3);
        cfg.add_edge(2, 1);

        let f = Function {
            ssa_alloc: ssa,
            phi_alloc: phis,
            blocks: cfg.as_cfg(true),
        };
        let mut s = make_test_shader(&sm, f);
        s.assign_regs();
        s.lower_par_copies();
        s.lower_copy_swap();

        let total_r2r: usize = s.functions[0]
            .blocks
            .iter()
            .map(|b| count_gpr_reg_to_reg_movs(b))
            .sum();
        assert_eq!(total_r2r, 0);
    }

    #[test]
    fn vec_dst_respects_phi_web_and_reg_out_hints() {
        let sm = ShaderModelInfo::new(120, 48, 16, 65536);
        let mut ssa = SSAValueAllocator::new();
        let mut phis = PhiAllocator::new();
        let mut labels = LabelAllocator::new();

        let cond = ssa.alloc(RegFile::Pred);
        let addr = ssa.alloc_vec(RegFile::GPR, 2);
        let ld_dst = ssa.alloc_vec(RegFile::GPR, 4);

        let p0 = phis.alloc();
        let p1 = phis.alloc();
        let p2 = phis.alloc();
        let p3 = phis.alloc();
        let d0 = ssa.alloc(RegFile::GPR);
        let d1 = ssa.alloc(RegFile::GPR);
        let d2 = ssa.alloc(RegFile::GPR);
        let d3 = ssa.alloc(RegFile::GPR);

        let lbl0 = labels.alloc();
        let lbl_then = labels.alloc();
        let lbl_else = labels.alloc();
        let lbl_merge = labels.alloc();

        let access = MemAccess {
            mem_type: MemType::B128,
            space: MemSpace::Global(MemAddrType::A64),
            order: MemOrder::Strong(MemScope::GPU),
            eviction_priority: MemEvictionPriority::Normal,
        };

        let mut phi_then = OpPhiSrcs::new();
        phi_then.srcs.push(p0, ld_dst[0].into());
        phi_then.srcs.push(p1, ld_dst[1].into());
        phi_then.srcs.push(p2, ld_dst[2].into());
        phi_then.srcs.push(p3, ld_dst[3].into());

        let mut phi_else = OpPhiSrcs::new();
        phi_else.srcs.push(p0, Src::ZERO);
        phi_else.srcs.push(p1, Src::ZERO);
        phi_else.srcs.push(p2, Src::ZERO);
        phi_else.srcs.push(p3, Src::ZERO);

        let mut phi_dsts = OpPhiDsts::new();
        phi_dsts.dsts.push(p0, d0.into());
        phi_dsts.dsts.push(p1, d1.into());
        phi_dsts.dsts.push(p2, d2.into());
        phi_dsts.dsts.push(p3, d3.into());

        let mut cfg = CFGBuilder::<_, _, FxBuildHasher>::new();
        cfg.add_node(
            0usize,
            BasicBlock {
                label: lbl0,
                uniform: true,
                instrs: vec![
                    Instr::new(OpUndef { dst: cond.into() }),
                    Instr::new(OpUndef {
                        dst: addr[0].into(),
                    }),
                    Instr::new(OpUndef {
                        dst: addr[1].into(),
                    }),
                    Instr::new(OpBra {
                        target: lbl_else,
                        cond: cond.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            1usize,
            BasicBlock {
                label: lbl_then,
                uniform: false,
                instrs: vec![
                    Instr::new(OpLd {
                        dst: ld_dst.into(),
                        addr: addr.into(),
                        uniform_addr: Src::ZERO,
                        pred: true.into(),
                        offset: 0,
                        stride: OffsetStride::X1,
                        access,
                    }),
                    Instr::new(phi_then),
                    Instr::new(OpBra {
                        target: lbl_merge,
                        cond: true.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            2usize,
            BasicBlock {
                label: lbl_else,
                uniform: false,
                instrs: vec![
                    Instr::new(phi_else),
                    Instr::new(OpBra {
                        target: lbl_merge,
                        cond: true.into(),
                    }),
                ],
            },
        );
        cfg.add_node(
            3usize,
            BasicBlock {
                label: lbl_merge,
                uniform: true,
                instrs: vec![
                    Instr::new(phi_dsts),
                    Instr::new(OpRegOut {
                        srcs: vec![d0.into(), d1.into(), d2.into(), d3.into()],
                    }),
                    Instr::new(OpExit {}),
                ],
            },
        );
        cfg.add_edge(0, 1);
        cfg.add_edge(0, 2);
        cfg.add_edge(1, 3);
        cfg.add_edge(2, 3);

        let f = Function {
            ssa_alloc: ssa,
            phi_alloc: phis,
            blocks: cfg.as_cfg(true),
        };
        let mut s = make_test_shader(&sm, f);
        s.assign_regs();
        s.lower_par_copies();
        s.lower_copy_swap();

        let total_r2r: usize = s.functions[0]
            .blocks
            .iter()
            .map(|b| count_gpr_reg_to_reg_movs(b))
            .sum();
        let total_movs: usize = s.functions[0]
            .blocks
            .iter()
            .map(|b| count_all_movs(b))
            .sum();

        assert_eq!(total_r2r, 0);
        assert_eq!(total_movs, 4);
    }
}
