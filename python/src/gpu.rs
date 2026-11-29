//! Whether this build can reach a GPU, and the wgpu client when it can.
//!
//! Two questions hide in "is there a GPU": was the extension built with the
//! `gpu` feature, fixed at wheel-build time, and does wgpu resolve an adapter
//! on this machine, which is legitimately "no" on a headless box or in a
//! container without the Vulkan loader. [`gpu_available`] answers both.

use pyo3::prelude::*;

/// The device client handed to the GPU path. Uninhabited without the `gpu`
/// feature, so an `Option` of it is always `None`.
#[cfg(feature = "gpu")]
pub type GpuClient = cubecl::prelude::Client;

/// The device client handed to the GPU path. Uninhabited without the `gpu`
/// feature, so an `Option` of it is always `None`.
#[cfg(not(feature = "gpu"))]
pub type GpuClient = std::convert::Infallible;

/// Stand up a wgpu client on the default device.
///
/// Acquiring a client panics rather than erroring when no adapter is found, so
/// the attempt is caught. Sound because the release profile is pinned to
/// `panic = "unwind"`, which pyo3 needs anyway. The panic hook is silenced
/// meanwhile, otherwise asking prints a backtrace to stderr.
///
/// ### Returns
///
/// The client: Metal on macOS, Vulkan or DX12 elsewhere. `None` if no adapter
/// resolves, or if it lacks the plane (subgroup) ops the NEBULA kernel needs,
/// as software adapters such as WARP do.
#[cfg(feature = "gpu")]
pub fn gpu_client() -> Option<GpuClient> {
    use cubecl::Device;
    use cubecl::features::Plane;
    use cubecl::wgpu::WgpuDevice;

    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let client = std::panic::catch_unwind(|| Device::from(WgpuDevice::default()).client()).ok();
    std::panic::set_hook(hook);
    client.filter(|c| c.properties().features.plane.contains(Plane::Ops))
}

/// Stub for builds without the `gpu` feature.
///
/// ### Returns
///
/// Always `None`.
#[cfg(not(feature = "gpu"))]
pub fn gpu_client() -> Option<GpuClient> {
    None
}

/// Whether `device="gpu"` can run here.
///
/// ### Returns
///
/// `True` only when this build has the `gpu` feature and wgpu resolves an
/// adapter with plane ops. Safe to call on any machine.
#[pyfunction]
pub fn gpu_available(py: Python<'_>) -> bool {
    py.detach(|| gpu_client().is_some())
}
