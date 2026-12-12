//! GA10x kernel-side memory for a GPU run by GSP-RM 580.178.04.
//!
//! With GSP-RM, NVIDIA's kernel side keeps client video memory, page tables and CPU mappings; GSP-RM keeps the
//! engines. This is that memory side (NVIDIA: `gpu_gspclient.c`, `kern_bus_gm107.c`, `kern_gmmu_tu102.c`; nouveau
//! `r535_bar_bar1_init`, `r535_mmu_vaspace_new`):
//!  - facts from `GET_GSP_STATIC_INFO`: the FB regions, GSP-RM's BAR1 / BAR2 root page directories, its internal
//!    client / device / subdevice, the GPU UUID, the engines exposed;
//!  - video memory reached through the BAR0 window (`NV_PBUS_BAR0_WINDOW` 0x1700, 1 MiB at BAR0 0x700000;
//!    `kbusSetBAR0WindowVidOffset_GM107` is still the GA102 path);
//!  - an allocator for kernel-side objects carved from the client heap (page tables, instance blocks, context
//!    buffers): 4 KiB pages, first fit in a bitmap, returned with their objects;
//!  - the BAR1 window: video memory 1:1 under GSP-RM's BAR1 root, 2 MiB pages (MMU format version 2: PDE =
//!    address >> 4 | aperture << 1, a 2 MiB PTE in the low half of a 16-byte PDE0 entry = address >> 4 | valid);
//!  - Hopper and later (`v3`): the window register moved (`NV_XAL_EP_BAR0_WINDOW`, `kbusSetBAR0WindowVidOffset_GH100`)
//!    and the tables are MMU format version 3, with one more directory level above (PDE4, `kgmmuFmtInitLevels_GH10X`);
//!  - TLB invalidates through `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE` (`kgmmuCommitTlbInvalidate_TU102`);
//!  - VA spaces whose page tables the kernel side owns, with GSP-RM's server-reserved range.
//!
//! Callers hold the RM API node's lock, or are the boot before the GPU is published.
use core::ffi::c_void;

use crate::ga10x_gsp::{Bytes, Regs, EINVAL, EIO, ENOMEM, ENOSPC, ETIMEDOUT};
use nv_rs_core::gpu::ga10x_gsp::{self as fw, VfTlbInvalidate};
use nv_rs_core::uvm::mmu_v3;

unsafe extern "C" {
    fn nv_rs_ga10x_bar0_fill32(pci: *mut c_void, offset: u64, value: u32, count: u32) -> i32;
    fn nv_rs_ga10x_bar0_write_vram_ptes(
        pci: *mut c_void,
        offset: u64,
        phys_start: u64,
        step_bytes: u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_ga10x_bar0_write_sysmem_ptes(
        pci: *mut c_void,
        offset: u64,
        dmas: *const u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_ga10x_bar0_write_sysmem_ptes_v3(
        pci: *mut c_void,
        offset: u64,
        dmas: *const u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bar1_zero(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_wc_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_wc_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_wc_read64(pci: *mut c_void, rel_off: u64, value: *mut u64) -> i32;
    fn nv_rs_pci_bar1_wc_write64(pci: *mut c_void, rel_off: u64, value: u64) -> i32;
    fn nv_rs_pci_bar1_wc_write_words(
        pci: *mut c_void,
        rel_off: u64,
        words: *const u32,
        count: u32,
    ) -> i32;
    fn nv_rs_pci_bar1_wc_fill32(pci: *mut c_void, rel_off: u64, value: u32, count: u32) -> i32;
    fn nv_rs_pci_bar1_wc_write_vram_ptes(
        pci: *mut c_void,
        rel_off: u64,
        phys_start: u64,
        step_bytes: u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_pci_bar1_wc_write_sysmem_ptes(
        pci: *mut c_void,
        rel_off: u64,
        dmas: *const u64,
        flags: u64,
        count: u32,
    ) -> i32;
    fn nv_rs_pci_bar1_wc_write_sysmem_ptes_v3(
        pci: *mut c_void,
        rel_off: u64,
        dmas: *const u64,
        flags: u64,
        count: u32,
    ) -> i32;
}

const PBUS_BAR0_WINDOW: u32 = 0x1700;
/// The same window from Hopper on; video memory only, so without a target field.
const XAL_EP_BAR0_WINDOW: u32 = 0x10_fd40;
const PRAMIN: u32 = 0x70_0000;
/// The page of `NV_VIRTUAL_FUNCTION_DOORBELL` (0x30090). Reached as coherent system memory of kind SMSKED_MESSAGE.
const VF_DOORBELL_PAGE: u64 = 0x3_0000;
const BAR1_DOORBELL_BYTES: u64 = 0x1_0000;

/// Queried boot footprints passed to [`Ga10xMem::init`] to size and place the internal VRAM pool.
pub(crate) struct PoolFootprint {
    pub gr_global_bytes: u64,
    pub gr_global_max_align: u64,
    pub gr_ctx_bytes: u64,
    pub has_display: bool,
}
/// `SPLIT_VAS_SERVER_RM_MANAGED_VA_START` / `_SIZE`: GSP-RM's range in a kernel-managed VA space.
pub(crate) const SPLIT_VAS_START: u64 = 0x1_0000_0000;
pub(crate) const SPLIT_VAS_SIZE: u64 = 0x2000_0000;

/// MMU v2 PDE to video memory: address 53:8 = pa >> 12 (pa >> 4), aperture 2:1 = 1.
pub(crate) const fn pde_vid(pa: u64) -> u64 {
    (pa >> 4) | 0x2
}

/// MMU v2 sparse PDE (PD3/PD2/PD1) and PD0 `DUAL_PDE` low qword (`kgmmuFmtFamiliesInit_GM200`
/// 0x290490..0x290624): `APERTURE = INVALID (0)`, `VOL = TRUE (1 << 3)`.
pub(crate) const SPARSE_PDE: u64 = 0x8;

/// MMU v2 sparse PTE (`make_sparse_pte_pascal` / `NV_MMU_VER2_PTE`): `VALID = FALSE (0)`,
/// `VOL = TRUE (1 << 3)`. Reads return 0 and writes are silently dropped without MMU fault.
pub(crate) const SPARSE_PTE: u64 = 0x8;

/// The memory side of one GA10x GPU. Valid all-zero.
pub(crate) struct Ga10xMem {
    pub regs: Regs,
    /// Hopper and later: MMU format version 3 (`MmuFormat::Ver3`).
    pub v3: bool,
    pub info: fw::StaticInfo,
    pub bar1_phys: u64,
    pub bar1_size: u64,
    /// User video memory nvdriver's allocator hands out: `[client_base, client_last]`.
    pub client_base: u64,
    pub client_last: u64,
    /// Effective `vram_limit_mb` / `vram_limit_mb_map` ceiling in bytes (0 = uncapped).
    pub vram_limit_bytes: u64,
    pub int_floor: u64,
    pub int_top: u64,
    map: *mut u64,
    pub int_used: u64,
    pub int_peak: u64,
    int_pages: usize,
    /// VRAM [0, bar1_mapped) is at BAR1 [0, bar1_mapped).
    pub bar1_mapped: u64,
    /// True when `[int_floor, int_top)` is write-combining mapped through BAR1 (`nv_rs_pci_bar1_wc_*`).
    pt_wc: bool,
    /// Where the doorbell page is in BAR1 (MMU format version 3), 0 = nowhere.
    pub bar1_doorbell: u64,
    /// A TU10x / TU11x, GA100 or GB20x GPU: its engines are exposed by NVIDIA's rule (`gsp_split_turing`), not by the
    /// RTX 3090's answers.
    pub ce_class_db: bool,
    /// Turing: `NV2080_CTRL_CE_UPDATE_CLASS_DB_PARAMS.stubbedCeMask` (bit i: COPYi has no physical engine), with
    /// the copy engines GSP-RM gave no runlist added.
    pub ce_stubbed: u32,
    /// Direct-mapped CPU-side cache of `(root, va >> 29, pd0_pa)` avoiding 3 BAR1 WC reads
    /// (`PD3 -> PD2 -> PD1`) on repeated maps/unmaps in the same 512 MiB region.
    pd0_cache: [(u64, u64, u64); 64],
}

impl Ga10xMem {
    #[inline(never)]
    pub fn init(
        &mut self,
        pci: *mut c_void,
        info: fw::StaticInfo,
        bar1_phys: u64,
        bar1_size: u64,
        v3: bool,
        pool: &PoolFootprint,
    ) -> Result<(), i32> {
        self.regs = Regs(pci);
        self.v3 = v3;
        self.info = info;
        self.bar1_phys = bar1_phys;
        self.bar1_size = bar1_size;
        let (bar1_usable, bar1_pt_bytes) =
            fw::bar1_usable_and_pt_bytes(bar1_size, info.fb_length, v3).unwrap_or((0, 0));
        let limit_mb = crate::adapter_start::effective_vram_limit_mb(pci);
        let Some(plan) = fw::plan_internal_vram_split(fw::InternalVramSpec {
            heap_base: info.heap_base,
            heap_limit: info.heap_limit,
            bar1_usable,
            vram_limit_mb: limit_mb,
            gr_global_bytes: pool.gr_global_bytes,
            gr_global_max_align: pool.gr_global_max_align,
            gr_ctx_bytes: pool.gr_ctx_bytes,
            bar1_pt_bytes,
            has_display: pool.has_display,
        }) else {
            return Err(ENOSPC);
        };
        self.int_pages = (plan.internal_bytes >> 12) as usize;
        self.int_floor = plan.int_floor;
        self.int_top = plan.int_top;
        self.client_base = plan.client_base;
        self.client_last = plan.client_last;
        self.vram_limit_bytes =
            nv_rs_core::mmu::vram::effective_vram_limit_bytes(info.fb_length, limit_mb);
        let p = crate::ga10x_gsp::alloc_zeroed(self.int_pages / 8).cast::<u64>();
        if p.is_null() {
            return Err(ENOMEM);
        }
        self.map = p;
        Ok(())
    }

    pub fn fini(&mut self) {
        for entry in &mut self.pd0_cache {
            *entry = core::hint::black_box((0, 0, 0));
        }
        if self.pt_wc {
            unsafe { nv_rs_pci_bar1_wc_unmap(self.regs.0) };
            self.pt_wc = false;
        }
        if !self.map.is_null() {
            crate::ga10x_gsp::note(
                self.regs.0,
                b"kernel-side video memory: peak, in use at teardown, reserved\0",
                self.int_peak,
                self.int_used,
                (self.int_pages as u64) << 12,
                0,
            );
            crate::ga10x_gsp::free(self.map.cast());
            self.map = core::ptr::null_mut();
        }
    }

    #[inline(always)]
    fn pt_wc_off(&self, fb: u64, bytes: u64) -> Option<u64> {
        if self.pt_wc
            && fb >= self.int_floor
            && fb.checked_add(bytes).is_some_and(|end| end <= self.int_top)
        {
            Some(fb - self.int_floor)
        } else {
            None
        }
    }

    // ---- video memory through the BAR0 window ----

    /// Points the 1 MiB window at `fb` (64 KiB steps); returns the BAR0 offset of `fb`.
    fn window(&self, fb: u64) -> u32 {
        let want = (fb >> 16) as u32; // TARGET (25:24) 0: video memory
        let reg = if self.v3 {
            XAL_EP_BAR0_WINDOW
        } else {
            PBUS_BAR0_WINDOW
        };
        if self.regs.rd(reg) != want {
            self.regs.wr(reg, want);
            let _ = self.regs.rd(reg);
        }
        PRAMIN + (fb & 0xffff) as u32
    }

    pub fn rd32(&self, fb: u64) -> u32 {
        let a = self.window(fb);
        self.regs.rd(a)
    }

    pub fn wr32(&self, fb: u64, v: u32) {
        let a = self.window(fb);
        self.regs.wr(a, v);
    }

    /// Writes `words` sequentially within a single 64 KiB BAR0 window (or via BAR1 WC when in kernel pool).
    pub fn wr32_words(&self, fb: u64, words: &[u32]) {
        if words.is_empty() {
            return;
        }
        if let Some(rel) = self.pt_wc_off(fb, (words.len() as u64) * 4) {
            if unsafe {
                nv_rs_pci_bar1_wc_write_words(self.regs.0, rel, words.as_ptr(), words.len() as u32)
            } == 0
            {
                return;
            }
        }
        let a = self.window(fb);
        for (i, &w) in words.iter().enumerate() {
            self.regs.wr(a + (i as u32) * 4, w);
        }
    }

    /// Drains any posted BAR1 WC page-table writes (matching `kbusFlushSingle_GV100` BAR1 readback)
    /// and pulses `NV_UFLUSH_FB_FLUSH` (`BAR0 + 0x70000`) so Display FE and GPU engines observe
    /// updated instance memory and page tables immediately before `tlb_invalidate()`.
    /// Returns `Err(ETIMEDOUT)` if the flush busy bits remain set after polling.
    pub fn fb_flush(&self) -> Result<(), i32> {
        if self.pt_wc {
            let mut dummy = 0u64;
            let _ = unsafe { nv_rs_pci_bar1_wc_read64(self.regs.0, 0, &mut dummy) };
        }
        self.regs.wr(0x7_0000, 1);
        for _ in 0..1000 {
            if self.regs.rd(0x7_0000) & 3 == 0 {
                return Ok(());
            }
        }
        Err(ETIMEDOUT)
    }

    pub fn rd64(&self, fb: u64) -> u64 {
        if (fb & 7) == 0 {
            if let Some(rel) = self.pt_wc_off(fb, 8) {
                let mut v = 0u64;
                if unsafe { nv_rs_pci_bar1_wc_read64(self.regs.0, rel, &mut v) } == 0 {
                    return v;
                }
            }
        }
        let a = self.window(fb);
        u64::from(self.regs.rd(a)) | u64::from(self.regs.rd(a + 4)) << 32
    }

    pub fn wr64(&self, fb: u64, v: u64) {
        if (fb & 7) == 0 {
            if let Some(rel) = self.pt_wc_off(fb, 8) {
                if unsafe { nv_rs_pci_bar1_wc_write64(self.regs.0, rel, v) } == 0 {
                    return;
                }
            }
        }
        let a = self.window(fb);
        self.regs.wr(a, v as u32);
        self.regs.wr(a + 4, (v >> 32) as u32);
    }

    /// `bytes` (4-byte multiple) of `v` from `fb`.
    #[inline(never)]
    pub fn fill(&self, mut fb: u64, v: u32, mut bytes: u64) -> Result<(), i32> {
        if (fb & 3) != 0 || (bytes & 3) != 0 {
            return Err(EINVAL);
        }
        let end = fb.checked_add(bytes).ok_or(EINVAL)?;
        if bytes > 0 && ((end - 1) >> 16) > 0x00ff_ffff {
            return Err(EINVAL);
        }
        if bytes > 0 && bytes <= u64::from(u32::MAX) * 4 {
            if let Some(rel) = self.pt_wc_off(fb, bytes) {
                if unsafe { nv_rs_pci_bar1_wc_fill32(self.regs.0, rel, v, (bytes / 4) as u32) } == 0
                {
                    return Ok(());
                }
            }
        }
        while bytes > 0 {
            let a = self.window(fb);
            let n = bytes.min(0x10_0000 - (fb & 0xffff));
            let rc =
                unsafe { nv_rs_ga10x_bar0_fill32(self.regs.0, u64::from(a), v, (n / 4) as u32) };
            if rc != 0 {
                return Err(rc);
            }
            fb += n;
            bytes -= n;
        }
        Ok(())
    }

    #[inline(never)]
    fn write_vram_ptes(
        &self,
        pt: u64,
        start_idx: u64,
        phys_start: u64,
        step_bytes: u64,
        flags: u64,
        count: u64,
    ) -> Result<(), i32> {
        if count == 0 {
            return Ok(());
        }
        // C batch writers encode `(pa >> 4) | flags` (MMU v2). For MMU v3, pre-shifting by 4
        // places `pa` directly at bits 51:12 (`0 << 4 == 0` for fill_ptes).
        let (phys_arg, step_arg) = if self.v3 {
            (phys_start << 4, step_bytes << 4)
        } else {
            (phys_start, step_bytes)
        };
        let dst = pt + start_idx * 8;
        if let Some(rel) = self.pt_wc_off(dst, count * 8) {
            let rc = unsafe {
                nv_rs_pci_bar1_wc_write_vram_ptes(
                    self.regs.0,
                    rel,
                    phys_arg,
                    step_arg,
                    flags,
                    count as u32,
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        let pt_bar0 = self.window(pt);
        let a = u64::from(pt_bar0 + (start_idx as u32) * 8);
        let rc = unsafe {
            nv_rs_ga10x_bar0_write_vram_ptes(
                self.regs.0,
                a,
                phys_arg,
                step_arg,
                flags,
                count as u32,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    #[inline(never)]
    fn write_sysmem_ptes(
        &self,
        pt: u64,
        start_idx: u64,
        dmas: &[u64],
        flags: u64,
    ) -> Result<(), i32> {
        let count = dmas.len() as u64;
        if count == 0 {
            return Ok(());
        }
        let dst = pt + start_idx * 8;
        if let Some(rel) = self.pt_wc_off(dst, count * 8) {
            let rc = unsafe {
                if self.v3 {
                    nv_rs_pci_bar1_wc_write_sysmem_ptes_v3(
                        self.regs.0,
                        rel,
                        dmas.as_ptr(),
                        flags,
                        count as u32,
                    )
                } else {
                    nv_rs_pci_bar1_wc_write_sysmem_ptes(
                        self.regs.0,
                        rel,
                        dmas.as_ptr(),
                        flags,
                        count as u32,
                    )
                }
            };
            if rc == 0 {
                return Ok(());
            }
        }
        let pt_bar0 = self.window(pt);
        let a = u64::from(pt_bar0 + (start_idx as u32) * 8);
        let rc = unsafe {
            if self.v3 {
                nv_rs_ga10x_bar0_write_sysmem_ptes_v3(
                    self.regs.0,
                    a,
                    dmas.as_ptr(),
                    flags,
                    count as u32,
                )
            } else {
                nv_rs_ga10x_bar0_write_sysmem_ptes(
                    self.regs.0,
                    a,
                    dmas.as_ptr(),
                    flags,
                    count as u32,
                )
            }
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(rc)
        }
    }

    #[inline(never)]
    fn zero_ptes(&self, pt: u64, start_idx: u64, count: u64) {
        if count == 0 {
            return;
        }
        let dst = pt + start_idx * 8;
        if let Some(rel) = self.pt_wc_off(dst, count * 8) {
            if unsafe { nv_rs_pci_bar1_wc_fill32(self.regs.0, rel, 0, (count as u32) * 2) } == 0 {
                return;
            }
        }
        let pt_bar0 = self.window(pt);
        let a = pt_bar0 + (start_idx as u32) * 8;
        let _ =
            unsafe { nv_rs_ga10x_bar0_fill32(self.regs.0, u64::from(a), 0, (count as u32) * 2) };
    }

    // ---- kernel-side video memory: 4 KiB pages, first fit ----

    fn bit(&self, i: usize) -> bool {
        unsafe { *self.map.add(i / 64) >> (i % 64) & 1 != 0 }
    }

    fn set_bits(&mut self, start: usize, n: usize, on: bool) {
        for i in start..start + n {
            let w = unsafe { &mut *self.map.add(i / 64) };
            if on {
                *w |= 1 << (i % 64);
            } else {
                *w &= !(1 << (i % 64));
            }
        }
    }

    /// `size` bytes at an address aligned to `align` (a power of two), zeroed; `None` when the area is full.
    #[inline(never)]
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        self.alloc_inner(size, align, false)
    }

    /// Like [`Self::alloc`], but places the allocation as high as possible in `[int_floor, int_top)`
    /// so permanent 4 KiB BAR1 identity tables do not occupy `int_floor + 0` and push a
    /// large-alignment GR global buffer (such as GB205's 50 MiB Attribute CB) to the next alignment
    /// boundary.
    #[inline(never)]
    fn alloc_top(&mut self, size: u64, align: u64) -> Option<u64> {
        self.alloc_inner(size, align, true)
    }

    #[inline(never)]
    fn alloc_inner(&mut self, size: u64, align: u64, top_down: bool) -> Option<u64> {
        if self.map.is_null() || size == 0 {
            return None;
        }
        let n = (fw::align_up(size, 0x1000) >> 12) as usize;
        let step = (align.max(0x1000).next_power_of_two() >> 12) as usize;
        // the first page index whose address is aligned
        let floor_page = (self.int_floor >> 12) as usize;
        let r = (step - floor_page % step) % step;
        let found = if !top_down {
            let mut i = r;
            let mut res = None;
            while i + n <= self.int_pages {
                if step == 1 && (i & 63) == 0 && i + 64 <= self.int_pages {
                    let w = unsafe { *self.map.add(i / 64) };
                    if w == u64::MAX {
                        i += 64;
                        continue;
                    }
                }
                match (i..i + n).find(|&k| self.bit(k)) {
                    None => {
                        res = Some(i);
                        break;
                    }
                    Some(used) => {
                        // the first aligned index past the used page
                        let next = used + 1;
                        i = next + (r + step - next % step) % step;
                    }
                }
            }
            res
        } else if n <= self.int_pages && self.int_pages - n >= r {
            let max_start = self.int_pages - n;
            let mut i = max_start - (max_start - r) % step;
            let mut res = None;
            loop {
                match (i..i + n).rev().find(|&k| self.bit(k)) {
                    None => {
                        res = Some(i);
                        break;
                    }
                    Some(used) => {
                        if used < n {
                            break;
                        }
                        let cand = used - n;
                        if cand < r {
                            break;
                        }
                        i = cand - (cand - r) % step;
                    }
                }
            }
            res
        } else {
            None
        };
        if let Some(i) = found {
            self.set_bits(i, n, true);
            self.int_used += (n as u64) << 12;
            self.int_peak = self.int_peak.max(self.int_used);
            let pa = self.int_floor + ((i as u64) << 12);
            if self.fill(pa, 0, (n as u64) << 12).is_err() {
                self.free(pa, size);
                return None;
            }
            return Some(pa);
        }
        crate::ga10x_gsp::error(
            self.regs.0,
            b"kernel-side video memory full (in use, wanted)\0",
            self.int_used,
            size,
            0,
            0,
        );
        None
    }

    /// Returns pages to the area; a range outside it or with free pages in it is refused (logged).
    #[inline(never)]
    pub fn free(&mut self, pa: u64, size: u64) {
        if pa == 0 || size == 0 || self.map.is_null() {
            return;
        }
        let size = fw::align_up(size, 0x1000);
        if pa < self.int_floor || pa + size > self.int_top || pa & 0xfff != 0 {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free outside the area (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return;
        }
        let start = ((pa - self.int_floor) >> 12) as usize;
        let n = (size >> 12) as usize;
        if (start..start + n).any(|k| !self.bit(k)) {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"kernel-side free of pages not allocated (pa, size)\0",
                pa,
                size,
                0,
                0,
            );
            return;
        }
        self.set_bits(start, n, false);
        self.int_used -= size;
    }

    // ---- TLB ----

    fn invalidate_wait(&self) -> Result<(), i32> {
        if crate::ga10x_gsp::poll_busy(200_000, || {
            self.regs.rd(fw::VF_MMU_INVALIDATE) & (1 << 31) == 0
        }) {
            Ok(())
        } else {
            Err(ETIMEDOUT)
        }
    }

    /// TLB invalidate of `pdb` (0 = every PDB).
    #[inline(never)]
    pub fn tlb_invalidate(&self, pdb: u64) -> Result<(), i32> {
        let command = if pdb == 0 {
            VfTlbInvalidate::AllPdbs
        } else {
            VfTlbInvalidate::VideoPdb(pdb)
        };
        command.issue(
            || self.invalidate_wait(),
            |reg, value| self.regs.wr(reg, value),
        )
    }

    fn update_bar1_root(&self, root: u64, entry: u64, turing: bool) -> Result<(), i32> {
        self.wr64(root, entry);
        if !turing {
            let _ = self.rd32(root);
            return self.tlb_invalidate(0);
        }

        // Drain the PRAMIN writes and verify the root before invalidating BAR1.
        if self.rd64(root) != entry {
            return Err(EIO);
        }
        VfTlbInvalidate::TuringBar1(root).issue(
            || self.invalidate_wait(),
            |reg, value| self.regs.wr(reg, value),
        )
    }

    // ---- page-table entries ----

    /// A directory entry to a table in video memory.
    fn pde(&self, pa: u64) -> u64 {
        if self.v3 {
            mmu_v3::make_single_pde(Some((pa, true)), false)
        } else {
            pde_vid(pa)
        }
    }

    /// The table a directory entry points to; `None` for a PTE or an entry without one.
    pub fn pde_target(&self, e: u64) -> Option<u64> {
        if self.v3 {
            mmu_v3::pde_child(e)
        } else if e & 1 != 0 || (e >> 1) & 3 == 0 {
            None
        } else {
            Some(((e >> 8) & ((1 << 46) - 1)) << 12)
        }
    }

    fn pte(&self, pa: u64, sys: bool, kind: u8, priv_only: bool, read_only: bool) -> u64 {
        if self.v3 {
            return mmu_v3::make_rm_pte(pa, sys, kind, priv_only, read_only);
        }
        // valid, aperture 0 video / 2 coherent system (+ VOL), PRIVILEGE (5), READ_ONLY (6), address 53:8, kind 63:56
        (pa >> 4)
            | 1
            | if sys { (2 << 1) | (1 << 3) } else { 0 }
            | if priv_only { 1 << 5 } else { 0 }
            | if read_only { 1 << 6 } else { 0 }
            | (u64::from(kind) << 56)
    }

    /// Sparse directory entry for a whole-leaf restore/unmap slot. v3 is encoding
    /// only here (there is no `PageTable` tree in this path): a PD0 directory slot
    /// takes `PDE_PCF_SPARSE_ATS_NOT_ALLOWED << 3` (0x18), while PT entries take
    /// `sparse_pte()` (0x8). v2 uses 0x8 in both slots (`SPARSE_PDE`/`SPARSE_PTE`).
    #[inline]
    fn sparse_pde(&self) -> u64 {
        if self.v3 {
            mmu_v3::PDE_PCF_SPARSE_ATS_NOT_ALLOWED << 3
        } else {
            SPARSE_PDE
        }
    }

    #[inline]
    fn sparse_pte(&self) -> u64 {
        if self.v3 {
            mmu_v3::make_sparse_pte()
        } else {
            SPARSE_PTE
        }
    }

    #[inline]
    fn pde_big(&self, pa: u64) -> u64 {
        if self.v3 {
            mmu_v3::make_dual_pde(Some((pa, true)), None, false)[0]
        } else {
            pde_vid(pa)
        }
    }

    /// The single format switch for range-map PTE flags: v2 sets VOL (bit 3) and
    /// READ_ONLY (bit 6) directly; v3 goes through `make_rm_pte`'s PCF (bit 0
    /// uncached, bits 2-3 read-only without atomics), with `volatile` OR-ed in as
    /// PCF bit 0. `make_rm_pte` forces sysmem uncached, so a cached (`volatile =
    /// false`) sysmem request must clear that bit again or it would silently map
    /// uncached; v2 encoded cacheability independently of the aperture.
    ///
    /// Video SMSKED_MESSAGE on v3 is the exact reflected encoding, which has no
    /// read-only or cacheable form: read-only video SMSKED maps are rejected
    /// before this is called (see `map4k_range_vram_flags_tracked` and the
    /// `gsp_route` admission check), and the cache choice does not apply to
    /// the reflected entry. Sysmem SMSKED_MESSAGE instead takes the ordinary
    /// `make_rm_pte` form, where read-only is honored.
    #[inline]
    fn pte_flags(&self, sys: bool, kind: u8, read_only: bool, volatile: bool) -> u64 {
        if self.v3 {
            mmu_v3::make_rm_range_pte_flags(sys, kind, read_only, volatile)
        } else {
            1u64
                | if sys { 2 << 1 } else { 0 }
                | (u64::from(kind) << 56)
                | if volatile { 1 << 3 } else { 0 }
                | if read_only { 1 << 6 } else { 0 }
        }
    }

    #[inline]
    fn leaf_pte(&self, pa: u64, flags: u64) -> u64 {
        if self.v3 {
            (pa & mmu_v3::PDE_ADDRESS) | flags
        } else {
            (pa >> 4) | flags
        }
    }

    #[inline]
    fn split_leaf_pte(&self, entry: u64) -> (u64, u64) {
        if self.v3 {
            (entry & mmu_v3::PDE_ADDRESS, entry & !mmu_v3::PDE_ADDRESS)
        } else {
            (
                ((entry >> 8) & ((1 << 46) - 1)) << 12,
                entry & !0x003f_ffff_ffff_ff00u64,
            )
        }
    }

    /// `va`'s entry in each directory from the root down, as byte offsets: the last one is the small-page half of its
    /// PD0 entry. Version 2: PD3 (4 x 8 B, VA 48:47), PD2 (512 x 8 B, 46:38), PD1 (37:29), PD0 (256 x 16 B, 28:21).
    /// Version 3: PD4 (2 x 8 B, VA 56) above, and PD3 is a full table (55:47).
    fn dirs(&self, va: u64) -> ([u64; 5], usize) {
        let (pd2, pd1) = (((va >> 38) & 0x1ff) * 8, ((va >> 29) & 0x1ff) * 8);
        let pd0 = ((va >> 21) & 0xff) * 16 + 8;
        if self.v3 {
            (
                [
                    ((va >> 56) & 1) * 8,
                    ((va >> 47) & 0x1ff) * 8,
                    pd2,
                    pd1,
                    pd0,
                ],
                5,
            )
        } else {
            ([((va >> 47) & 3) * 8, pd2, pd1, pd0, 0], 4)
        }
    }

    // ---- BAR1 ----

    /// Maps video memory 1:1 into BAR1 under GSP-RM's BAR1 root (2 MiB pages), then checks a word both ways. The
    /// extent is published (`bar1_mapped`) only once the invalidate and the check succeeded; on any failure the
    /// tables go back.
    ///
    /// The window can be shorter than video memory and shorter than one PD0 covers (`fw::bar1_identity_extent`). The
    /// last PD0 is then filled only as far as BAR1 goes; its other PTEs stay invalid (`alloc` zeroes the page).
    #[inline(never)]
    pub fn bar1_identity(&mut self, turing: bool) -> Result<(), i32> {
        // The last 2 MiB go to the doorbell in version 3 (`kfifoConstructUsermodeMemdescs_GH100`): `vram` is what is left.
        let doorbell_bytes = if self.v3 { fw::BAR1_DOORBELL_SLOT } else { 0 };
        let Some((len, n_pd0, vram)) =
            fw::bar1_identity_extent(self.bar1_size, self.info.fb_length)
                .and_then(|(len, n)| Some((len, n, len.checked_sub(doorbell_bytes)?)))
                .filter(|e| e.2 != 0)
        else {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"BAR1 window: no usable extent (BAR1 bytes, video memory bytes)\0",
                self.bar1_size,
                self.info.fb_length,
                0,
                0,
            );
            return Err(EINVAL);
        };
        let root = self.info.bar1_pde;
        let old = self.rd64(root);
        if turing && (old as u32 == u32::MAX || (old >> 32) as u32 == u32::MAX) {
            crate::ga10x_gsp::error(
                self.regs.0,
                b"BAR1 root: unreadable entry (root, entry)\0",
                root,
                old,
                0,
                0,
            );
            return Err(EIO);
        }
        // the directories between the root and PD0, a page each: PD1, PD2 and, in version 3, PD3.
        // Place them at the top of the internal pool so `int_floor + 0` stays free for aligned GR globals.
        let uppers: u64 = if self.v3 { 3 } else { 2 };
        let Some(pd1) = self.alloc_top(uppers << 12, 0x1000) else {
            return Err(ENOMEM);
        };
        let Some(pd0) = self.alloc_top((n_pd0 as u64) << 12, 0x1000) else {
            self.free(pd1, uppers << 12);
            return Err(ENOMEM);
        };
        let mut va = 0u64;
        while va < len {
            let pte = self.pte(va, false, 0, false, false);
            self.wr64(pd0 + (va >> 21) * 16, pte);
            va += 2 << 20;
        }
        for i in 0..n_pd0 as u64 {
            self.wr64(pd1 + 8 * i, self.pde(pd0 + (i << 12)));
        }
        for i in 1..uppers {
            self.wr64(pd1 + (i << 12), self.pde(pd1 + ((i - 1) << 12)));
        }
        let mut small = None;
        if self.v3 {
            let Some(pt) = self.alloc_top(0x1000, 0x1000) else {
                self.free(pd0, (n_pd0 as u64) << 12);
                self.free(pd1, uppers << 12);
                return Err(ENOMEM);
            };
            for i in 0..BAR1_DOORBELL_BYTES >> 12 {
                let reg = VF_DOORBELL_PAGE + (i << 12);
                self.wr64(
                    pt + 8 * i,
                    self.pte(
                        reg,
                        true,
                        mmu_v3::PTE_KIND_SMSKED_MESSAGE as u8,
                        false,
                        false,
                    ),
                );
            }
            let [big, small_pde] = mmu_v3::make_dual_pde(None, Some((pt, true)), false);
            self.wr64(pd0 + (vram >> 21) * 16, big);
            self.wr64(pd0 + (vram >> 21) * 16 + 8, small_pde);
            small = Some(pt);
        }
        let entry = self.pde(pd1 + ((uppers - 1) << 12));
        let r = self
            .update_bar1_root(root, entry, turing)
            .and_then(|()| self.bar1_check(vram));
        if let Err(e) = r {
            let rollback = self.update_bar1_root(root, old, turing);
            // without the invalidate the GPU may still walk these tables: then they stay allocated
            if rollback.is_ok() {
                self.free(pd0, (n_pd0 as u64) << 12);
                self.free(pd1, uppers << 12);
                if let Some(pt) = small {
                    self.free(pt, 0x1000);
                }
            }
            crate::ga10x_gsp::error(
                self.regs.0,
                b"BAR1 window: setup failed (error, rollback error)\0",
                e as u64,
                rollback.err().unwrap_or(0) as u64,
                0,
                0,
            );
            return Err(e);
        }
        self.bar1_mapped = vram;
        self.bar1_doorbell = if self.v3 { vram } else { 0 };
        if self.int_top <= vram {
            let wc_rc = unsafe {
                nv_rs_pci_bar1_wc_map(self.regs.0, self.int_floor, self.int_top - self.int_floor)
            };
            if wc_rc == 0 {
                self.pt_wc = true;
            }
            crate::ga10x_gsp::note(
                self.regs.0,
                b"BAR1 PT pool WC map (floor, bytes, rc)\0",
                self.int_floor,
                self.int_top - self.int_floor,
                wc_rc as u64,
                0,
            );
        }
        crate::ga10x_gsp::note(
            self.regs.0,
            b"BAR1 window: VRAM 1:1 (bytes, PD1, PD0, root)\0",
            len,
            pd1,
            pd0,
            root,
        );
        Ok(())
    }

    /// Zeroes newly allocated video memory (4-byte aligned, typically 4 KiB granular): it may hold
    /// what another process left there, and programs rely on it being zero. Uses the fast 1:1 BAR1
    /// window for the prefix below `bar1_mapped` and falls back to the verified BAR0/PRAMIN window
    /// for any tail at or above `bar1_mapped`, failing closed if any byte cannot be zeroed.
    #[inline(never)]
    pub fn zero(&self, phys: u64, bytes: u64) -> Result<(), i32> {
        fw::zero_vram_range(
            phys,
            bytes,
            self.bar1_mapped,
            EINVAL,
            |at, len| unsafe { nv_rs_pci_bar1_zero(self.regs.0, at, len) } == 0,
            |at, len| self.fill(at, 0, len),
        )
    }

    /// A word written through the BAR0 window reads back through BAR1, and the other way round.
    #[inline(never)]
    fn bar1_check(&self, mapped_len: u64) -> Result<(), i32> {
        let va = fw::bar1_probe_va(self.client_base, self.client_last, mapped_len).ok_or(EINVAL)?;
        let pci = self.regs.0;
        if unsafe { nv_rs_pci_bar1_map(pci, va, 0x1000) } != 0 {
            return Err(EIO);
        }
        self.wr32(va, 0x6a10_2b1a);
        let (mut got, mut flush) = (0u32, 0u32);
        unsafe {
            nv_rs_pci_bar1_read32(pci, 0, &mut got);
            nv_rs_pci_bar1_write32(pci, 4, 0x51de_0ba1);
            nv_rs_pci_bar1_read32(pci, 4, &mut flush);
            nv_rs_pci_bar1_unmap(pci);
        }
        let back = self.rd32(va + 4);
        self.wr32(va, 0);
        self.wr32(va + 4, 0);
        crate::ga10x_gsp::note(
            pci,
            b"BAR1 check: window->BAR1, BAR1->window (want 6a102b1a, 51de0ba1)\0",
            u64::from(got),
            u64::from(back),
            0,
            0,
        );
        if got == 0x6a10_2b1a && back == 0x51de_0ba1 {
            Ok(())
        } else {
            Err(EIO)
        }
    }

    // ---- VA spaces the kernel side manages ----

    /// The page directories of a new kernel-managed VA space down to the PD0 that covers GSP-RM's reserved range,
    /// and `NV90F1_CTRL_VASPACE_COPY_SERVER_RESERVED_PDES_PARAMS` (0xb8 bytes) for them: levels PD3 0x20 bytes
    /// (shift 47), PD2 / PD1 / PD0 0x1000 bytes (38 / 29 / 21), video memory, 2 MiB pages, as NVIDIA's kernel side
    /// sent them on this card. Version 3: PD4 0x10 bytes (shift 56) above, and PD3 0x1000 bytes. Returns the root.
    #[inline(never)]
    pub fn vas_server_pdes(&mut self, params: &mut [u8]) -> Result<u64, i32> {
        const SHIFT: [u32; 5] = [56, 47, 38, 29, 21];
        let (shift, root_size) = if self.v3 {
            (&SHIFT[..], 0x10)
        } else {
            (&SHIFT[1..], 0x20)
        };
        let n = shift.len();
        let mut pd = [0u64; 5];
        let va = SPLIT_VAS_START;
        if params.len() < 0xb8 {
            return Err(EINVAL);
        }
        for i in 0..n {
            match self.alloc(0x1000, 0x1000) {
                Some(p) => pd[i] = p,
                None => {
                    for &p in pd[..i].iter() {
                        self.free(p, 0x1000);
                    }
                    return Err(ENOMEM);
                }
            }
        }
        // each directory down to PD1 -> the next one (PD0's entries are GSP-RM's)
        let (dirs, _) = self.dirs(va);
        for i in 0..n - 1 {
            self.wr64(pd[i] + dirs[i], self.pde(pd[i + 1]));
        }
        if let Err(e) = self.fb_flush() {
            for &p in pd[..n].iter() {
                self.free(p, 0x1000);
            }
            return Err(e);
        }
        fw::zero(&mut params[..0xb8]);
        let w = |p: &mut [u8], o: usize, v: u64| fw::wr64(p, o, v).map_err(|_| EINVAL);
        w(params, 0x08, 0x20_0000)?;
        w(params, 0x10, va)?;
        w(params, 0x18, va + SPLIT_VAS_SIZE - 1)?;
        fw::wr32(params, 0x20, n as u32).map_err(|_| EINVAL)?;
        for i in 0..n {
            let l = 0x28 + 24 * i;
            w(params, l, pd[i])?;
            w(params, l + 8, if i == 0 { root_size } else { 0x1000 })?;
            fw::wr32(params, l + 16, 1).map_err(|_| EINVAL)?;
            fw::wr32(params, l + 20, shift[i]).map_err(|_| EINVAL)?;
        }
        Ok(pd[0])
    }

    #[inline(never)]
    fn fill_ptes(&self, pt: u64, start_idx: u64, count: u64, val: u64) {
        if count == 0 {
            return;
        }
        if val == 0 {
            self.zero_ptes(pt, start_idx, count);
        } else {
            let _ = self.write_vram_ptes(pt, start_idx, 0, 0, val, count);
        }
    }

    #[inline(never)]
    fn fill_sparse_table(&self, table: u64, is_pd0: bool) {
        let sparse = self.sparse_pde();
        if is_pd0 {
            // PD0 holds 256 × 16-byte DUAL_PDE entries; sparse pattern is (low = sparse, high = 0)
            // (`kgmmuFmtFamiliesInit_GM200` 0x2905be..0x290624). `table` is zeroed by `alloc`.
            for i in 0..256u64 {
                self.wr64(table + i * 16, sparse);
            }
        } else {
            self.fill_ptes(table, 0, 512, sparse);
        }
    }

    /// The child table a directory entry points to, made (zeroed, or initialized to
    /// sparse entries when splitting a sparse PDE) from the kernel-side area when absent.
    #[inline(never)]
    fn pde_child(&mut self, table: u64, off: u64, child_is_pd0: bool) -> Option<u64> {
        let e = self.rd64(table + off);
        if let Some(child) = self.pde_target(e) {
            return Some(child);
        }
        let child = self.alloc(0x1000, 0x1000)?;
        if e == self.sparse_pde() {
            self.fill_sparse_table(child, child_is_pd0);
        }
        self.wr64(table + off, self.pde(child));
        Some(child)
    }

    /// Maps one 4 KiB page at `va` in the kernel-managed space with root `root` (PD3): PD3 (4 x 8 B, VA 48:47), PD2
    /// (512 x 8 B, 46:38), PD1 (512 x 8 B, 37:29), PD0 (256 x 16 B, 28:21; the small-page table in the upper 8
    /// bytes), PT (512 x 8 B, 20:12). `sys`: coherent system memory. `kind`: `NV_MMU_VER2_PTE_KIND` (bits 63:56).
    #[inline(never)]
    pub fn map4k(&mut self, root: u64, va: u64, pa: u64, sys: bool) -> Result<(), i32> {
        self.map4k_kind(root, va, pa, sys, 0)
    }

    /// Walks PD4 (v3) -> PD3 -> PD2 -> PD1 for `va`, creating missing directories (splitting sparse PDEs).
    #[inline(never)]
    fn ensure_pd1(&mut self, root: u64, va: u64) -> Result<u64, i32> {
        let pd3 = if self.v3 {
            self.pde_child(root, ((va >> 56) & 1) * 8, false)
                .ok_or(ENOMEM)?
        } else {
            root
        };
        let pd3_idx = if self.v3 {
            (va >> 47) & 0x1ff
        } else {
            (va >> 47) & 3
        };
        let pd2 = self.pde_child(pd3, pd3_idx * 8, false).ok_or(ENOMEM)?;
        self.pde_child(pd2, ((va >> 38) & 0x1ff) * 8, false)
            .ok_or(ENOMEM)
    }

    #[inline(always)]
    fn pd0_slot(root: u64, key: u64) -> usize {
        (((root >> 12).wrapping_mul(0x9e37_79b9)) ^ key) as usize & 63
    }

    /// Invalidates all cached PD0 entries belonging to VA space `root` (called on VAS teardown).
    pub fn invalidate_pd0_cache_root(&mut self, root: u64) {
        for entry in &mut self.pd0_cache {
            if entry.0 == root {
                *entry = core::hint::black_box((0, 0, 0));
            }
        }
    }

    /// Invalidates the cached PD0 entry covering `(root, va)` (called when a PD1 slot is cleared).
    pub fn invalidate_pd0_cache_va(&mut self, root: u64, va: u64) {
        let key = va >> 29;
        let slot = Self::pd0_slot(root, key);
        if self.pd0_cache[slot].0 == root && self.pd0_cache[slot].1 == key {
            self.pd0_cache[slot] = core::hint::black_box((0, 0, 0));
        }
    }

    /// Walks PD3 -> PD2 -> PD1 -> PD0 for `va`, creating missing directories, and returns PD0 PA.
    #[inline(never)]
    fn ensure_pd0(&mut self, root: u64, va: u64) -> Result<u64, i32> {
        let key = va >> 29;
        let slot = Self::pd0_slot(root, key);
        let (c_root, c_key, c_pd0) = self.pd0_cache[slot];
        if c_pd0 != 0 && c_root == root && c_key == key {
            return Ok(c_pd0);
        }
        let pd1 = self.ensure_pd1(root, va)?;
        let pd0 = self
            .pde_child(pd1, ((va >> 29) & 0x1ff) * 8, true)
            .ok_or(ENOMEM)?;
        self.pd0_cache[slot] = (root, key, pd0);
        Ok(pd0)
    }

    /// Walks PD4 (v3) -> PD3 -> PD2 -> PD1 for `va` without allocating; returns `None` if absent.
    #[inline(never)]
    fn find_pd1(&self, root: u64, va: u64) -> Option<u64> {
        let pd3 = if self.v3 {
            self.pde_target(self.rd64(root + ((va >> 56) & 1) * 8))?
        } else {
            root
        };
        let pd3_idx = if self.v3 {
            (va >> 47) & 0x1ff
        } else {
            (va >> 47) & 3
        };
        let pd2 = self.pde_target(self.rd64(pd3 + pd3_idx * 8))?;
        self.pde_target(self.rd64(pd2 + ((va >> 38) & 0x1ff) * 8))
    }

    /// Walks PD4 (v3) -> PD3 -> PD2 -> PD1 -> PD0 for `va` without allocating; returns `None` if absent.
    #[inline(never)]
    fn find_pd0(&self, root: u64, va: u64) -> Option<u64> {
        let key = va >> 29;
        let slot = Self::pd0_slot(root, key);
        let (c_root, c_key, c_pd0) = self.pd0_cache[slot];
        if c_pd0 != 0 && c_root == root && c_key == key {
            return Some(c_pd0);
        }
        let pd1 = self.find_pd1(root, va)?;
        self.pde_target(self.rd64(pd1 + ((va >> 29) & 0x1ff) * 8))
    }

    /// Demotes an active 2 MiB PD0 leaf PTE at `pd0 + slot_off` into a 4 KiB Small-PT at `pd0 + slot_off + 8`.
    #[inline(never)]
    fn demote_2m_to_4k(&mut self, pd0: u64, slot_off: u64) -> Result<u64, i32> {
        let low = self.rd64(pd0 + slot_off);
        let small_pt = self.pde_child(pd0, slot_off + 8, false).ok_or(ENOMEM)?;
        if (low & 1) != 0 {
            let (base_pa, flags) = self.split_leaf_pte(low);
            self.write_vram_ptes(small_pt, 0, base_pa, 0x1000, flags, 512)?;
            self.wr64(pd0 + slot_off, 0);
        }
        Ok(small_pt)
    }

    /// Demotes an active 2 MiB PD0 leaf PTE at `pd0 + slot_off` into a 64 KiB Big-PT at `pd0 + slot_off`.
    #[inline(never)]
    fn demote_2m_to_64k(&mut self, pd0: u64, slot_off: u64) -> Result<u64, i32> {
        let low = self.rd64(pd0 + slot_off);
        let big_pt = self.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
        if (low & 1) != 0 {
            let (base_pa, flags) = self.split_leaf_pte(low);
            if let Err(e) = self.write_vram_ptes(big_pt, 0, base_pa, 0x1_0000, flags, 32) {
                self.free(big_pt, 0x1000);
                return Err(e);
            }
        }
        self.wr64(pd0 + slot_off, self.pde_big(big_pt));
        Ok(big_pt)
    }

    /// Demotes one valid 64 KiB Big-PT entry (`big_idx` in `0..32`) into 16 × 4 KiB Small-PT entries.
    #[inline(never)]
    fn demote_64k_to_4k(&self, big_pt: u64, small_pt: u64, big_idx: u64) -> Result<(), i32> {
        let entry = self.rd64(big_pt + big_idx * 8);
        if (entry & 1) != 0 {
            let (base_pa, flags) = self.split_leaf_pte(entry);
            self.write_vram_ptes(small_pt, big_idx * 16, base_pa, 0x1000, flags, 16)?;
            self.wr64(big_pt + big_idx * 8, 0);
        }
        Ok(())
    }

    /// Ensures the Small-PT for `cur_va` exists and has no overlapping 2 MiB / 64 KiB entries
    /// (including sparse entries) in `[pt_idx .. pt_idx + chunk)`.
    #[inline(never)]
    fn prepare_small_pt_with_pd0(
        &mut self,
        pd0: u64,
        cur_va: u64,
        pt_idx: u64,
        chunk: u64,
    ) -> Result<u64, i32> {
        let slot_off = ((cur_va >> 21) & 0xff) * 16;
        let low = self.rd64(pd0 + slot_off);
        if (low & 1) != 0 {
            return self.demote_2m_to_4k(pd0, slot_off);
        }
        let sparse_pte = self.sparse_pte();
        if low == self.sparse_pde() {
            let small_pt = self.pde_child(pd0, slot_off + 8, false).ok_or(ENOMEM)?;
            self.fill_ptes(small_pt, 0, 512, sparse_pte);
            self.wr64(pd0 + slot_off, 0);
            return Ok(small_pt);
        }
        let small_pt = self.pde_child(pd0, slot_off + 8, false).ok_or(ENOMEM)?;
        if let Some(big_pt) = self.pde_target(low) {
            let b0 = pt_idx >> 4;
            let b1 = (pt_idx + chunk - 1) >> 4;
            for bi in b0..=b1 {
                let entry = self.rd64(big_pt + bi * 8);
                if (entry & 1) != 0 {
                    self.demote_64k_to_4k(big_pt, small_pt, bi)?;
                } else if entry == sparse_pte {
                    self.fill_ptes(small_pt, bi * 16, 16, sparse_pte);
                    self.wr64(big_pt + bi * 8, 0);
                }
            }
        }
        Ok(small_pt)
    }

    #[inline(never)]
    fn prepare_small_pt(
        &mut self,
        root: u64,
        cur_va: u64,
        pt_idx: u64,
        chunk: u64,
    ) -> Result<u64, i32> {
        let pd0 = self.ensure_pd0(root, cur_va)?;
        self.prepare_small_pt_with_pd0(pd0, cur_va, pt_idx, chunk)
    }

    /// The child table a directory entry points to, made (zeroed, from the kernel-side area) when absent.
    #[inline(never)]
    fn pde_child_v3(&mut self, table: u64, off: u64) -> Option<u64> {
        if let Some(child) = self.pde_target(self.rd64(table + off)) {
            return Some(child);
        }
        let child = self.alloc(0x1000, 0x1000)?;
        self.wr64(table + off, self.pde(child));
        Some(child)
    }

    /// Maps one 4 KiB page at `va` in the kernel-managed space with root `root`: the directories of `dirs`, then PT
    /// (512 x 8 B, VA 20:12). `sys`: coherent system memory. `kind`: `NV_MMU_PTE_KIND_*`. `priv_only`, `read_only`:
    /// the privilege and read-only bits (version 3: their `PCF` values).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map4k_flags(
        &mut self,
        root: u64,
        va: u64,
        pa: u64,
        sys: bool,
        kind: u8,
        priv_only: bool,
        read_only: bool,
    ) -> Result<(), i32> {
        if self.v3 {
            let (dirs, n) = self.dirs(va);
            let mut pt = root;
            for &off in &dirs[..n] {
                pt = self.pde_child_v3(pt, off).ok_or(ENOMEM)?;
            }
            let pte = self.pte(pa, sys, kind, priv_only, read_only);
            self.wr64(pt + ((va >> 12) & 0x1ff) * 8, pte);
        } else {
            let pt_idx = (va >> 12) & 0x1ff;
            let pt = self.prepare_small_pt(root, va, pt_idx, 1)?;
            let pte = self.pte(pa, sys, kind, priv_only, read_only);
            self.wr64(pt + pt_idx * 8, pte);
        }
        Ok(())
    }

    /// Maps one 4 KiB unprivileged read-write page with explicit `NV_MMU_PTE_KIND_*`.
    #[inline(never)]
    pub fn map4k_kind(
        &mut self,
        root: u64,
        va: u64,
        pa: u64,
        sys: bool,
        kind: u8,
    ) -> Result<(), i32> {
        self.map4k_flags(root, va, pa, sys, kind, false, false)
    }

    /// Maps `pages_n` contiguous 4 KiB VRAM pages starting at `(va, phys_start)` using MMU v2
    /// 2 MiB huge pages (PD0 low leaf PTE) and 64 KiB big pages (PD0 low Big-PT) wherever aligned,
    /// falling back to 4 KiB Small-PT entries for unaligned head/tail regions.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn map4k_range_vram(
        &mut self,
        root: u64,
        va: u64,
        phys_start: u64,
        pages_n: u64,
        kind: u8,
    ) -> Result<(), i32> {
        self.map4k_range_vram_flags(root, va, phys_start, pages_n, kind, false, false)
    }

    /// Variant of [`Self::map4k_range_vram`] programming explicit MMU v2 `read_only` (bit 6)
    /// and `volatile` (bit 3) PTE attributes.
    #[allow(dead_code)]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map4k_range_vram_flags(
        &mut self,
        root: u64,
        va: u64,
        phys_start: u64,
        pages_n: u64,
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), i32> {
        self.map4k_range_vram_flags_tracked(
            root,
            va,
            phys_start,
            pages_n,
            kind,
            read_only,
            volatile,
        )
        .map_err(|(e, _)| e)
    }

    /// Like [`Self::map4k_range_vram_flags`], returning `Err((errno, written_pages))` on failure
    /// where `written_pages` is the exact count of 4 KiB-equivalent pages whose PTEs were written
    /// before the error (0 if the first writer call rejected before modifying any PTE).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map4k_range_vram_flags_tracked(
        &mut self,
        root: u64,
        va: u64,
        phys_start: u64,
        pages_n: u64,
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), (i32, u64)> {
        // The v3 SMSKED reflected PTE is read/write atomic uncached and has no
        // read-only encoding. Reject read-only requests here, before any PTE is
        // written, instead of silently upgrading them to read/write. v2 has a
        // read-only bit and keeps accepting them.
        if pages_n > 0
            && self.v3
            && read_only
            && u64::from(kind) == mmu_v3::PTE_KIND_SMSKED_MESSAGE
        {
            return Err((EINVAL, 0));
        }
        let flags = self.pte_flags(false, kind, read_only, volatile);
        // Reflected SMSKED entries carry no address bits: keep them on the
        // 4 KiB path below, which writes pa 0, instead of the 2 MiB/64 KiB
        // fast paths, which would OR the physical address into the entry.
        let sked_reflected =
            self.v3 && u64::from(kind) == mmu_v3::PTE_KIND_SMSKED_MESSAGE;
        let sparse_pde = self.sparse_pde();
        let sparse_pte = self.sparse_pte();
        let mut done = 0u64;
        let mut cached_pd0_key = u64::MAX;
        let mut cached_pd0 = 0u64;
        while done < pages_n {
            let cur_va = va + (done << 12);
            let cur_pa = phys_start + (done << 12);
            let pt_idx = (cur_va >> 12) & 0x1ff;
            let slot_rem = (pages_n - done).min(512 - pt_idx);
            let pd0_key = cur_va >> 29;
            let pd0 = if pd0_key == cached_pd0_key {
                cached_pd0
            } else {
                let p = self.ensure_pd0(root, cur_va).map_err(|e| (e, done))?;
                cached_pd0_key = pd0_key;
                cached_pd0 = p;
                p
            };
            let slot_off = ((cur_va >> 21) & 0xff) * 16;
            let low = self.rd64(pd0 + slot_off);
            let high = self.rd64(pd0 + slot_off + 8);

            // Fast path 1: 2 MiB huge page in PD0 low 8 bytes (0 PT allocs, 1 GPU TLB entry).
            if !sked_reflected
                && pt_idx == 0
                && slot_rem == 512
                && (cur_pa & 0x1f_ffff) == 0
                && high == 0
                && (low == 0 || low == sparse_pde || (low & 1) != 0)
            {
                self.wr64(pd0 + slot_off, self.leaf_pte(cur_pa, flags));
                done += 512;
                continue;
            }

            // Fast path 2: 64 KiB big pages in PD0 low Big-PT (32 entries/PD0, 16x fewer TLB entries).
            if !sked_reflected && (pt_idx & 0xf) == 0 && slot_rem >= 16 && (cur_pa & 0xffff) == 0 {
                let n_big = slot_rem >> 4;
                let big_idx = pt_idx >> 4;
                let big_pt = if (low & 1) != 0 {
                    self.demote_2m_to_64k(pd0, slot_off)
                        .map_err(|e| (e, done))?
                } else if let Some(p) = self.pde_target(low) {
                    p
                } else {
                    let p = self.alloc(0x1000, 0x1000).ok_or((ENOMEM, done))?;
                    if low == sparse_pde && high == 0 {
                        self.fill_ptes(p, 0, 32, sparse_pte);
                    }
                    self.wr64(pd0 + slot_off, self.pde_big(p));
                    p
                };
                self.write_vram_ptes(big_pt, big_idx, cur_pa, 0x1_0000, flags, n_big)
                    .map_err(|e| (e, done))?;
                if let Some(small_pt) = self.pde_target(high) {
                    self.zero_ptes(small_pt, pt_idx, n_big * 16);
                }
                done += n_big * 16;
                continue;
            }

            // Path 3: 4 KiB small pages (if VA/PA share 64 KiB alignment phase, align up to next 64 KiB boundary).
            let chunk = if ((cur_va ^ cur_pa) & 0xffff) == 0 && (pt_idx & 0xf) != 0 {
                slot_rem.min(16 - (pt_idx & 0xf))
            } else {
                slot_rem
            };
            let small_pt = self
                .prepare_small_pt_with_pd0(pd0, cur_va, pt_idx, chunk)
                .map_err(|e| (e, done))?;
            let (pa_arg, step_arg) = if sked_reflected {
                (0, 0)
            } else {
                (cur_pa, 0x1000)
            };
            self.write_vram_ptes(small_pt, pt_idx, pa_arg, step_arg, flags, chunk)
                .map_err(|e| (e, done))?;
            done += chunk;
        }
        Ok(())
    }

    /// Maps a slice of 4 KiB coherent system-memory DMA addresses starting at `va` with MMU v2
    /// PTE `kind` (bits 63:56), demoting any overlapping 2 MiB / 64 KiB entries and writing PTEs
    /// via BAR1 WC (or BAR0 fallback).
    #[allow(dead_code)]
    #[inline(never)]
    pub fn map4k_range_sysmem(
        &mut self,
        root: u64,
        va: u64,
        dmas: &[u64],
        kind: u8,
    ) -> Result<(), i32> {
        self.map4k_range_sysmem_flags(root, va, dmas, kind, false, true)
    }

    /// Variant of [`Self::map4k_range_sysmem`] programming explicit MMU v2 `read_only` (bit 6)
    /// and `volatile` (bit 3) PTE attributes.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn map4k_range_sysmem_flags(
        &mut self,
        root: u64,
        va: u64,
        dmas: &[u64],
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), i32> {
        self.map4k_range_sysmem_flags_tracked(root, va, dmas, kind, read_only, volatile)
            .map_err(|(e, _)| e)
    }

    /// Like [`Self::map4k_range_sysmem_flags`], returning `Err((errno, written_pages))` on failure
    /// where `written_pages` is the exact count of pages whose PTEs were written before the error.
    #[inline(never)]
    pub fn map4k_range_sysmem_flags_tracked(
        &mut self,
        root: u64,
        va: u64,
        dmas: &[u64],
        kind: u8,
        read_only: bool,
        volatile: bool,
    ) -> Result<(), (i32, u64)> {
        let flags = self.pte_flags(true, kind, read_only, volatile);
        let total = dmas.len() as u64;
        let mut done = 0u64;
        let mut cached_pd0_key = u64::MAX;
        let mut cached_pd0 = 0u64;
        while done < total {
            let cur_va = va + (done << 12);
            let pt_idx = (cur_va >> 12) & 0x1ff;
            let chunk = (total - done).min(512 - pt_idx);
            let pd0_key = cur_va >> 29;
            let pd0 = if pd0_key == cached_pd0_key {
                cached_pd0
            } else {
                let p = self.ensure_pd0(root, cur_va).map_err(|e| (e, done))?;
                cached_pd0_key = pd0_key;
                cached_pd0 = p;
                p
            };
            let pt = self
                .prepare_small_pt_with_pd0(pd0, cur_va, pt_idx, chunk)
                .map_err(|e| (e, done))?;
            let slice = &dmas[done as usize..(done + chunk) as usize];
            self.write_sysmem_ptes(pt, pt_idx, slice, flags)
                .map_err(|e| (e, done))?;
            done += chunk;
        }
        Ok(())
    }

    /// Marks all unmapped entries in `[va, va + len)` as MMU v2 sparse (`SPARSE_PDE` / `SPARSE_PTE`,
    /// `VOL = 1, VALID = 0`), using 512 MiB PD1 and 2 MiB PD0 sparse entries wherever aligned so
    /// multi-gigabyte Vulkan sparse pools require only a handful of page-table writes.
    #[inline(never)]
    pub fn sparsify_range(&mut self, root: u64, va: u64, len: u64) -> Result<(), i32> {
        let sparse_pde = self.sparse_pde();
        let sparse_pte = self.sparse_pte();
        let mut cur_va = va & !0xfff;
        let mut rem = len.div_ceil(0x1000).saturating_mul(0x1000);
        while rem > 0 {
            // Fast path 1: 512 MiB aligned PD1 sparse entry.
            if (cur_va & 0x1fff_ffff) == 0 && rem >= 0x2000_0000 {
                let pd1 = self.ensure_pd1(root, cur_va)?;
                let idx = (cur_va >> 29) & 0x1ff;
                let e = self.rd64(pd1 + idx * 8);
                if e == 0 {
                    self.wr64(pd1 + idx * 8, sparse_pde);
                    cur_va += 0x2000_0000;
                    rem -= 0x2000_0000;
                    continue;
                } else if e == sparse_pde {
                    cur_va += 0x2000_0000;
                    rem -= 0x2000_0000;
                    continue;
                }
            }

            // Fast path 2: 2 MiB aligned PD0 sparse DUAL_PDE entry.
            let pd0 = self.ensure_pd0(root, cur_va)?;
            let slot_off = ((cur_va >> 21) & 0xff) * 16;
            let low = self.rd64(pd0 + slot_off);
            let high = self.rd64(pd0 + slot_off + 8);
            if (cur_va & 0x1f_ffff) == 0 && rem >= 0x20_0000 {
                if low == 0 && high == 0 {
                    self.wr64(pd0 + slot_off, sparse_pde);
                    cur_va += 0x20_0000;
                    rem -= 0x20_0000;
                    continue;
                } else if low == sparse_pde && high == 0 {
                    cur_va += 0x20_0000;
                    rem -= 0x20_0000;
                    continue;
                }
            }

            let pt_idx = (cur_va >> 12) & 0x1ff;
            let slot_pages = (rem >> 12).min(512 - pt_idx);
            if low == sparse_pde && high == 0 {
                let step = slot_pages << 12;
                cur_va += step;
                rem -= step;
                continue;
            }

            // Fast path 3: 64 KiB aligned Big-PT sparse entries when no Small-PT is present.
            if (pt_idx & 0xf) == 0 && slot_pages >= 16 && high == 0 && (low & 1) == 0 {
                let n_big = slot_pages >> 4;
                let big_idx = pt_idx >> 4;
                let big_pt = if let Some(p) = self.pde_target(low) {
                    p
                } else {
                    let p = self.alloc(0x1000, 0x1000).ok_or(ENOMEM)?;
                    self.wr64(pd0 + slot_off, self.pde_big(p));
                    p
                };
                for bi in big_idx..big_idx + n_big {
                    if self.rd64(big_pt + bi * 8) == 0 {
                        self.wr64(big_pt + bi * 8, sparse_pte);
                    }
                }
                let step = (n_big * 16) << 12;
                cur_va += step;
                rem -= step;
                continue;
            }

            // Path 4: 4 KiB Small-PT sparse entries (preserve any already-valid PTEs).
            if (low & 1) != 0 {
                let step = slot_pages << 12;
                cur_va += step;
                rem -= step;
                continue;
            }
            let chunk = if (pt_idx & 0xf) != 0 && high == 0 {
                slot_pages.min(16 - (pt_idx & 0xf))
            } else {
                slot_pages
            };
            let small_pt = self.prepare_small_pt(root, cur_va, pt_idx, chunk)?;
            for i in pt_idx..pt_idx + chunk {
                if self.rd64(small_pt + i * 8) == 0 {
                    self.wr64(small_pt + i * 8, sparse_pte);
                }
            }
            let step = chunk << 12;
            cur_va += step;
            rem -= step;
        }
        Ok(())
    }

    /// Clears all sparse and valid entries in `[va, va + len)` back to `0` (`INVALID`) when a
    /// `FLAG_SPARSE` virtual range is freed. Propagates any page-table allocation error when
    /// splitting a partial 512 MiB / 2 MiB / 64 KiB entry so the caller preserves the reservation.
    #[inline(never)]
    pub fn unsparsify_range(&mut self, root: u64, va: u64, len: u64) -> Result<(), i32> {
        let sparse_pde = self.sparse_pde();
        let page_off = va & 0xfff;
        let mut cur_va = va & !0xfff;
        let mut rem = page_off
            .saturating_add(len)
            .div_ceil(0x1000)
            .saturating_mul(0x1000);
        while rem > 0 {
            let pd1_rem = 0x2000_0000 - (cur_va & 0x1fff_ffff);
            let Some(pd1) = self.find_pd1(root, cur_va) else {
                let step = rem.min(pd1_rem);
                cur_va += step;
                rem -= step;
                continue;
            };
            let pd1_idx = (cur_va >> 29) & 0x1ff;
            let pd1_e = self.rd64(pd1 + pd1_idx * 8);
            if pd1_e == 0 {
                let step = rem.min(pd1_rem);
                cur_va += step;
                rem -= step;
                continue;
            }
            if pd1_e == sparse_pde {
                if (cur_va & 0x1fff_ffff) == 0 && rem >= 0x2000_0000 {
                    self.wr64(pd1 + pd1_idx * 8, 0);
                    self.invalidate_pd0_cache_va(root, cur_va);
                    cur_va += 0x2000_0000;
                    rem -= 0x2000_0000;
                    continue;
                }
                self.ensure_pd0(root, cur_va)?;
            }
            let slot_rem_bytes = 0x20_0000 - (cur_va & 0x1f_ffff);
            let step = rem.min(slot_rem_bytes);
            if let Some(pd0) = self.find_pd0(root, cur_va) {
                let slot_off = ((cur_va >> 21) & 0xff) * 16;
                let low = self.rd64(pd0 + slot_off);
                let high = self.rd64(pd0 + slot_off + 8);
                if low == sparse_pde && high == 0 {
                    if (cur_va & 0x1f_ffff) == 0 && step == 0x20_0000 {
                        self.wr64(pd0 + slot_off, 0);
                    } else {
                        let small_pt = self.prepare_small_pt(
                            root,
                            cur_va,
                            (cur_va >> 12) & 0x1ff,
                            step >> 12,
                        )?;
                        self.zero_ptes(small_pt, (cur_va >> 12) & 0x1ff, step >> 12);
                    }
                    cur_va += step;
                    rem -= step;
                    continue;
                }
            }
            self.unmap4k_range_opt(root, cur_va, step >> 12, false)?;
            cur_va += step;
            rem -= step;
        }
        Ok(())
    }

    /// Clears `pages_n` 4 KiB-equivalent VA pages starting at `va` across 2 MiB leaf PTEs,
    /// 64 KiB Big-PTs, and 4 KiB Small-PTs (demoting cleanly on partial unmaps). When
    /// `restore_sparse` is true, unmapped entries revert to sparse PTE (`0x8`) instead of `0`.
    /// Propagates demotion allocation errors on partial unmaps while keeping whole-leaf clears
    /// allocation-free.
    #[inline(never)]
    pub fn unmap4k_range_opt(
        &mut self,
        root: u64,
        va: u64,
        pages_n: u64,
        restore_sparse: bool,
    ) -> Result<(), i32> {
        let sparse_pde = self.sparse_pde();
        let sparse_pte = self.sparse_pte();
        let fill_val = if restore_sparse { sparse_pte } else { 0 };
        let mut done = 0u64;
        let mut cached_pd0_key = u64::MAX;
        let mut cached_pd0: Option<u64> = None;
        while done < pages_n {
            let cur_va = va + (done << 12);
            let pt_idx = (cur_va >> 12) & 0x1ff;
            let chunk = (pages_n - done).min(512 - pt_idx);
            let pd0_key = cur_va >> 29;
            let pd0_opt = if pd0_key == cached_pd0_key {
                cached_pd0
            } else {
                let p = self.find_pd0(root, cur_va);
                cached_pd0_key = pd0_key;
                cached_pd0 = p;
                p
            };
            if let Some(pd0) = pd0_opt {
                let slot_off = ((cur_va >> 21) & 0xff) * 16;
                let low = self.rd64(pd0 + slot_off);
                let high = self.rd64(pd0 + slot_off + 8);
                if (low & 1) != 0 {
                    if pt_idx == 0 && chunk == 512 {
                        self.wr64(pd0 + slot_off, if restore_sparse { sparse_pde } else { 0 });
                    } else {
                        let small_pt = self.demote_2m_to_4k(pd0, slot_off)?;
                        self.fill_ptes(small_pt, pt_idx, chunk, fill_val);
                    }
                } else {
                    let mut created_small = false;
                    if let Some(big_pt) = self.pde_target(low) {
                        let b0 = pt_idx >> 4;
                        let b1 = (pt_idx + chunk - 1) >> 4;
                        for bi in b0..=b1 {
                            let b_start = bi * 16;
                            let b_end = b_start + 16;
                            let u_start = pt_idx.max(b_start);
                            let u_end = (pt_idx + chunk).min(b_end);
                            if u_start == b_start && u_end == b_end {
                                self.wr64(big_pt + bi * 8, if high == 0 { fill_val } else { 0 });
                            } else {
                                let entry = self.rd64(big_pt + bi * 8);
                                if (entry & 1) != 0 {
                                    let small_pt =
                                        self.pde_child(pd0, slot_off + 8, false).ok_or(ENOMEM)?;
                                    created_small = true;
                                    self.demote_64k_to_4k(big_pt, small_pt, bi)?;
                                    self.fill_ptes(small_pt, u_start, u_end - u_start, fill_val);
                                } else if entry == sparse_pte && !restore_sparse {
                                    let small_pt =
                                        self.pde_child(pd0, slot_off + 8, false).ok_or(ENOMEM)?;
                                    created_small = true;
                                    self.fill_ptes(small_pt, b_start, 16, sparse_pte);
                                    self.wr64(big_pt + bi * 8, 0);
                                    self.zero_ptes(small_pt, u_start, u_end - u_start);
                                }
                            }
                        }
                    }
                    let cur_high = if high != 0 {
                        high
                    } else if created_small {
                        self.rd64(pd0 + slot_off + 8)
                    } else {
                        0
                    };
                    if let Some(small_pt) = self.pde_target(cur_high) {
                        self.fill_ptes(small_pt, pt_idx, chunk, fill_val);
                    }
                }
            }
            done += chunk;
        }
        Ok(())
    }

    /// Clears `pages_n` 4 KiB-equivalent VA pages starting at `va` to `0` (`INVALID`).
    #[inline(never)]
    pub fn unmap4k_range(&mut self, root: u64, va: u64, pages_n: u64) -> Result<(), i32> {
        self.unmap4k_range_opt(root, va, pages_n, false)
    }

    /// Clears one 4 KiB PTE at `va` in the kernel-managed space `root` if mapped.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn unmap4k(&mut self, root: u64, va: u64) {
        if self.v3 {
            let (dirs, n) = self.dirs(va);
            let mut pt = root;
            for &off in &dirs[..n] {
                let Some(child) = self.pde_target(self.rd64(pt + off)) else {
                    return;
                };
                pt = child;
            }
            self.wr64(pt + ((va >> 12) & 0x1ff) * 8, 0);
        } else {
            let _ = self.unmap4k_range(root, va, 1);
        }
    }

    /// `GspStaticConfigInfo.engineCaps` by `NV2080_ENGINE_TYPE` (on an RTX 3090: GR0 1, COPY0..4 9..0xd, NVDEC0
    /// 0x13, NVENC0 0x1b, SW 0x22, SEC2 0x26, OFA 0x33). NVIDIA's kernel side exposes all but SEC2 and COPY4 (its
    /// GET_ENGINES_V2 and CE_GET_ALL_CAPS answers on this card; CE4 work faults with RC 71 when a client uses it).
    pub fn exposed_engines(&self) -> nv_rs_core::gpu::gsp_split_turing::ExposedEngines {
        use nv_rs_core::gpu::gsp_split_turing::{ExposedEngines, ExposurePolicy};
        let policy = if self.ce_class_db {
            ExposurePolicy::ClassDatabase { stubbed_ce_mask: self.ce_stubbed }
        } else {
            ExposurePolicy::LegacySplit
        };
        ExposedEngines::from_report(&self.info.engine_caps, policy)
    }
}

/// A heap buffer for one GSP-RM parameter block (kept off the stack).
pub(crate) fn params(len: usize) -> Result<Bytes, i32> {
    Bytes::zeroed(len.max(16))
}

#[cfg(test)]
mod tests {
    use super::*;

    // `Ga10xMem` is documented valid all-zero, and the helpers below read only
    // `v3`, so a zeroed instance is enough to pin the v2/v3 encodings.
    fn mem(v3: bool) -> Ga10xMem {
        let mut m: Ga10xMem = unsafe { core::mem::zeroed() };
        m.v3 = v3;
        m
    }

    #[test]
    fn sparse_encodings_differ_by_slot_only_on_v3() {
        let v3 = mem(true);
        // Whole-leaf restore writes a directory entry (0x18); PT entries use 0x8.
        assert_eq!(v3.sparse_pde(), 0x18);
        assert_eq!(v3.sparse_pte(), 0x8);
        let v2 = mem(false);
        assert_eq!(v2.sparse_pde(), SPARSE_PDE);
        assert_eq!(v2.sparse_pte(), SPARSE_PTE);
    }

    #[test]
    fn pte_flags_v2_bits_are_unchanged() {
        let v2 = mem(false);
        assert_eq!(v2.pte_flags(false, 6, true, true), (6u64 << 56) | 0x49);
        // v2 sysmem without volatile has no VOL bit: cached stays cached.
        assert_eq!(v2.pte_flags(true, 0, false, false), 0x5);
        assert_eq!(v2.pte_flags(true, 0, false, true), 0xd);
    }

    #[test]
    fn v3_read_only_smsked_range_map_is_rejected_before_writes() {
        let mut v3 = mem(true);
        let kind = mmu_v3::PTE_KIND_SMSKED_MESSAGE as u8;
        // The guard runs before any page-table walk, so this needs no hardware.
        assert_eq!(
            v3.map4k_range_vram_flags_tracked(0, 0, 0, 1, kind, true, false),
            Err((EINVAL, 0))
        );
    }

    #[test]
    fn leaf_pte_and_split_roundtrip_in_both_formats() {
        let pa = 0x1_2345_6000u64;
        let v3 = mem(true);
        let flags3 = v3.pte_flags(false, 0, false, false);
        let entry3 = v3.leaf_pte(pa, flags3);
        assert_eq!(entry3, 0x1_2345_6081);
        assert_eq!(v3.split_leaf_pte(entry3), (pa, flags3));

        let v2 = mem(false);
        let flags2 = v2.pte_flags(false, 6, true, true);
        let entry2 = v2.leaf_pte(pa, flags2);
        assert_eq!(entry2, (pa >> 4) | flags2);
        // v2 split keeps the full flags word (kind bits included): demotion
        // passes it verbatim to the batch writers, so dropping kind would
        // corrupt the rewritten leaf entries.
        assert_eq!(v2.split_leaf_pte(entry2), (pa, flags2));
    }
}
