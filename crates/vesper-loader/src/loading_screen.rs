//! Native title loading-screen state probe and boot-timer bypass.
//!
//! Instead of guessing whether the title's own loading / slideshow overlay has
//! finished from per-frame draw counts (the engine pre-renders 10k–20k 3D draws
//! per frame *behind* its loading slideshow for tens of seconds before
//! dismissing it), this module verifies known code signatures in the mapped
//! title image and exposes the title's authoritative `ms_Context` state global
//! (`0` = no loading screen active, non-zero = boot/landing/slideshow/transition).
//!
//! When `VESPER_SKIP_INTRO=1` is active, it also short-circuits the title's
//! hardcoded 8.0-second minimum display timer thunk (`return true`) so the
//! loading screen shuts down the exact frame streaming completes rather than
//! waiting out an artificial timer.
//!
//! Every target offset is verified against exact machine-code bytes before
//! reading or patching; if any byte differs (a different title build), the
//! corresponding feature is skipped cleanly with no memory modification.

use std::sync::atomic::AtomicI32;

/// Image offsets for the verified retail build.
const SET_CONTEXT_RVA: usize = 0x0225_72d0;
const RENDER_LOADING_RVA: usize = 0x04fd_1b20;
const CAN_FINISH_SHUTDOWN_RVA: usize = 0x04fd_2280;
const MIN_DISPLAY_TIMER_THUNK_RVA: usize = 0x0011_f810;

/// Global `i32` loading context (`0` = inactive, `1..=5` = active boot/slideshow/transition).
pub const LOADING_CONTEXT_RVA: usize = 0x0745_3ed0;

/// Exact prologue of `SetContext(int)` referencing `[rip + 0x051fcbf5]` -> `0x07453ed0`.
const SET_CONTEXT_SIG: [u8; 21] = [
    0x56, 0x48, 0x83, 0xec, 0x20, 0x8b, 0x05, 0xf5, 0xcb, 0x1f, 0x05, 0x39, 0xc8, 0x75, 0x06,
    0x48, 0x83, 0xc4, 0x20, 0x5e, 0xc3,
];

/// Exact prologue of `RenderLoadingScreens()` referencing `[rip + 0x0248239c]` -> `0x07453ed0`.
const RENDER_LOADING_SIG: [u8; 24] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x40, 0x8b,
    0x2d, 0x9c, 0x23, 0x48, 0x02, 0x85, 0xed, 0x74, 0x09,
];

/// Exact bytes of `CanFinishShutdown()` tail-jumping to `MIN_DISPLAY_TIMER_THUNK_RVA`.
const CAN_FINISH_SHUTDOWN_SIG: [u8; 43] = [
    0x48, 0x83, 0xec, 0x28, 0x8a, 0x05, 0x7e, 0x1c, 0x48, 0x02, 0xa8, 0x01, 0x74, 0x16, 0xe8,
    0xad, 0x68, 0xef, 0xff, 0xe8, 0x88, 0xd5, 0x14, 0xfb, 0x48, 0x89, 0xc1, 0x48, 0x83, 0xc4,
    0x28, 0xe9, 0x6c, 0xd5, 0x14, 0xfb, 0x31, 0xc0, 0x48, 0x83, 0xc4, 0x28, 0xc3,
];

/// `jmp +0x6b` thunk to the 8.0-second minimum display timer check.
const MIN_DISPLAY_TIMER_THUNK_SIG: [u8; 5] = [0xe9, 0x6b, 0x00, 0x00, 0x00];

/// Replacement for the 8.0-second timer thunk: `mov al, 1; ret; nop; nop`.
const RETURN_TRUE_PATCH: [u8; 5] = [0xb0, 0x01, 0xc3, 0x90, 0x90];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttachReport {
    /// Verified pointer to the title's `ms_Context` global (`i32`), if signatures matched.
    pub context_ptr: Option<*const AtomicI32>,
    /// True if the 8.0-second minimum shutdown display timer thunk was bypassed.
    pub min_timer_bypassed: bool,
}

fn bytes_match(base: usize, image_size: usize, rva: usize, expected: &[u8]) -> bool {
    let Some(end) = rva.checked_add(expected.len()) else {
        return false;
    };
    if end > image_size {
        return false;
    }
    // SAFETY: caller guarantees `[base, base + image_size)` is a mapped title image.
    let slice = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
    slice == expected
}

/// Verifies title loading-screen signatures, returns the verified pointer to
/// `ms_Context` (`0x07453ed0`), and optionally patches the 8.0-second minimum
/// display timer thunk when `bypass_min_timer` is true.
///
/// # Safety
/// `base` and `image_size` must describe a mapped title image that has not yet
/// started executing (`execute == true` pre-entry phase).
pub unsafe fn attach(base: usize, image_size: usize, bypass_min_timer: bool) -> AttachReport {
    let context_verified = bytes_match(base, image_size, SET_CONTEXT_RVA, &SET_CONTEXT_SIG)
        && bytes_match(base, image_size, RENDER_LOADING_RVA, &RENDER_LOADING_SIG)
        && LOADING_CONTEXT_RVA + std::mem::size_of::<i32>() <= image_size;

    let context_ptr = if context_verified {
        Some((base + LOADING_CONTEXT_RVA) as *const AtomicI32)
    } else {
        None
    };

    let mut min_timer_bypassed = false;
    if bypass_min_timer
        && bytes_match(
            base,
            image_size,
            CAN_FINISH_SHUTDOWN_RVA,
            &CAN_FINISH_SHUTDOWN_SIG,
        )
        && bytes_match(
            base,
            image_size,
            MIN_DISPLAY_TIMER_THUNK_RVA,
            &MIN_DISPLAY_TIMER_THUNK_SIG,
        )
    {
        let target = (base + MIN_DISPLAY_TIMER_THUNK_RVA) as *mut u8;
        let mut old_protect = 0u32;
        // SAFETY: target lies within mapped `.text`; temporarily make writable to patch 5 bytes.
        let ok = unsafe {
            windows_sys::Win32::System::Memory::VirtualProtect(
                target.cast(),
                RETURN_TRUE_PATCH.len(),
                windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE,
                &mut old_protect,
            )
        };
        if ok != 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    RETURN_TRUE_PATCH.as_ptr(),
                    target,
                    RETURN_TRUE_PATCH.len(),
                );
                let _ = windows_sys::Win32::System::Memory::VirtualProtect(
                    target.cast(),
                    RETURN_TRUE_PATCH.len(),
                    old_protect,
                    &mut old_protect,
                );
                let _ = windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(),
                    target.cast(),
                    RETURN_TRUE_PATCH.len(),
                );
            }
            min_timer_bypassed = true;
        }
    }

    AttachReport {
        context_ptr,
        min_timer_bypassed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rip_relative_displacements_resolve_to_loading_context_rva() {
        // SET_CONTEXT_RVA: 5-byte prologue + 6-byte `mov eax, [rip+disp32]` (ends at +11)
        let disp_set = i32::from_le_bytes(SET_CONTEXT_SIG[7..11].try_into().unwrap()) as isize;
        assert_eq!((SET_CONTEXT_RVA as isize + 11 + disp_set) as usize, LOADING_CONTEXT_RVA);

        // RENDER_LOADING_RVA: 14-byte prologue + 6-byte `mov ebp, [rip+disp32]` (ends at +20)
        let disp_render =
            i32::from_le_bytes(RENDER_LOADING_SIG[16..20].try_into().unwrap()) as isize;
        assert_eq!(
            (RENDER_LOADING_RVA as isize + 20 + disp_render) as usize,
            LOADING_CONTEXT_RVA
        );

        // CAN_FINISH_SHUTDOWN_RVA: `jmp rel32` at +31..+36 targets MIN_DISPLAY_TIMER_THUNK_RVA
        let disp_jmp =
            i32::from_le_bytes(CAN_FINISH_SHUTDOWN_SIG[32..36].try_into().unwrap()) as isize;
        assert_eq!(
            (CAN_FINISH_SHUTDOWN_RVA as isize + 36 + disp_jmp) as usize,
            MIN_DISPLAY_TIMER_THUNK_RVA
        );
    }
}
