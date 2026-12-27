use crate::{
    static_text, Error, FrameGenBackend, FrameGenChoice, Fsr4Variant, InstalledAssets, Result,
    Scaler,
};
use ash::vk;
use std::ffi::{c_char, c_void, CStr};
use usvk_sys as sys;

/// What a GPU, or a device created on it, can run.
#[derive(Clone, Copy, Debug)]
pub struct GpuCapabilities {
    pub raw: sys::UsVkGpuCapabilities,
}

/// Whether a menu should offer something, and why not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Availability {
    pub available: bool,
    /// What is missing; empty when available.
    pub reason: &'static str,
}

impl GpuCapabilities {
    /// # Safety
    /// `physical_device` must be a live handle.
    pub unsafe fn query(physical_device: vk::PhysicalDevice) -> Result<Self> {
        let mut raw = sys::UsVkGpuCapabilities::default();
        sys::usvkQueryDeviceCapabilities(physical_device, &mut raw)
            .then_some(Self { raw })
            .ok_or(Error::Vulkan)
    }

    /// What is left once only the features in `info` are enabled.
    ///
    /// # Safety
    /// Every pointer in `info`, including its `p_next` chain, must be valid.
    pub unsafe fn enabled_by(&self, info: &vk::DeviceCreateInfo<'_>) -> Self {
        let mut raw = sys::UsVkGpuCapabilities::default();
        sys::usvkIntersectEnabledCapabilities(&self.raw, std::ptr::from_ref(info).cast(), &mut raw);
        Self { raw }
    }

    pub fn device_name(&self) -> String {
        crate::field_text(&self.raw.deviceName)
    }

    pub fn scaler(&self, scaler: Scaler, assets: Option<&InstalledAssets>) -> Availability {
        availability(|reason| {
            // SAFETY: every pointer is valid for the call.
            unsafe {
                sys::usvkCheckScalerSupport(&self.raw, assets_ptr(assets), scaler.to_raw(), reason)
            }
        })
    }

    pub fn frame_generation(
        &self,
        scaler: Scaler,
        assets: Option<&InstalledAssets>,
    ) -> Availability {
        availability(|reason| {
            // SAFETY: every pointer is valid for the call.
            unsafe {
                sys::usvkCheckFrameGenSupport(
                    &self.raw,
                    assets_ptr(assets),
                    scaler.to_raw(),
                    reason,
                )
            }
        })
    }

    /// The frame generator for `choice`, or why it cannot be used.
    pub fn select_frame_generator(
        &self,
        scaler: Scaler,
        choice: FrameGenChoice,
        assets: Option<&InstalledAssets>,
    ) -> std::result::Result<FrameGenBackend, &'static str> {
        let mut backend = sys::UsVkFrameGenBackend::USVK_FRAMEGEN_BACKEND_FSR3;
        let result = availability(|reason| {
            // SAFETY: every pointer is valid for the call.
            unsafe {
                sys::usvkSelectFrameGenBackend(
                    &self.raw,
                    assets_ptr(assets),
                    scaler.to_raw(),
                    choice.to_raw(),
                    &mut backend,
                    reason,
                )
            }
        });
        FrameGenBackend::from_raw(backend)
            .filter(|_| result.available)
            .ok_or(result.reason)
    }

    pub fn fsr4_variant(
        &self,
        variant: Fsr4Variant,
        assets: Option<&InstalledAssets>,
    ) -> Availability {
        availability(|reason| {
            // SAFETY: every pointer is valid for the call.
            unsafe {
                sys::usvkCheckFsr4VariantSupport(
                    &self.raw,
                    assets_ptr(assets),
                    variant.to_raw(),
                    reason,
                )
            }
        })
    }

    /// What [`Scaler::Auto`] would pick.
    pub fn auto_scaler(&self, assets: Option<&InstalledAssets>) -> Scaler {
        // SAFETY: both pointers are valid for the call.
        Scaler::from_raw(unsafe { sys::usvkResolveAutoScaler(&self.raw, assets_ptr(assets)) })
            .unwrap_or(Scaler::Off)
    }
}

fn assets_ptr(assets: Option<&InstalledAssets>) -> *const sys::UsVkInstalledAssets {
    assets.map_or(std::ptr::null(), |assets| &assets.raw)
}

fn availability(check: impl FnOnce(*mut *const c_char) -> bool) -> Availability {
    let mut reason = std::ptr::null();
    let available = check(&mut reason);
    Availability {
        available,
        reason: if available { "" } else { static_text(reason) },
    }
}

/// The features and extensions the scalers can use on a GPU, ready to enable.
///
/// It brings its own `PhysicalDeviceFeatures` and Vulkan 1.1, 1.2 and 1.3
/// feature structs, and Vulkan allows only one of each. Set the features your
/// renderer needs through [`core`](Self::core), [`vulkan11`](Self::vulkan11)
/// and so on, rather than chaining structs of your own.
pub struct DeviceFeatures {
    raw: Box<sys::UsVkRequiredDeviceFeatures>,
    // The DLSS 5 shaders need this, and the library's own list omits it.
    #[cfg(feature = "neural-render")]
    workgroup_layout: Box<vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR<'static>>,
}

impl DeviceFeatures {
    /// # Safety
    /// `physical_device` must be a live handle that came from `instance`.
    #[cfg_attr(not(feature = "neural-render"), allow(unused_variables))]
    pub unsafe fn query(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
    ) -> Result<Self> {
        let mut raw = Box::<sys::UsVkRequiredDeviceFeatures>::default();
        if !sys::usvkQueryRequiredDeviceFeatures(physical_device, &mut *raw) {
            return Err(Error::Vulkan);
        }
        #[cfg(feature = "neural-render")]
        let workgroup_layout = {
            let mut layout =
                Box::<vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR>::default();
            let mut vulkan12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut *layout)
                .push_next(&mut vulkan12);
            instance.get_physical_device_features2(physical_device, &mut features);
            raw.vk12.shader_subgroup_extended_types = vulkan12.shader_subgroup_extended_types;
            layout.p_next = std::ptr::null_mut();
            layout
        };
        Ok(Self {
            raw,
            #[cfg(feature = "neural-render")]
            workgroup_layout,
        })
    }

    pub fn core(&mut self) -> &mut vk::PhysicalDeviceFeatures {
        &mut self.raw.core10
    }

    pub fn vulkan11(&mut self) -> &mut vk::PhysicalDeviceVulkan11Features<'static> {
        &mut self.raw.vk11
    }

    pub fn vulkan12(&mut self) -> &mut vk::PhysicalDeviceVulkan12Features<'static> {
        &mut self.raw.vk12
    }

    pub fn vulkan13(&mut self) -> &mut vk::PhysicalDeviceVulkan13Features<'static> {
        &mut self.raw.vk13
    }

    /// Extensions to enable as well as your own.
    pub fn extension_names(&self) -> Vec<&'static CStr> {
        #[cfg_attr(not(feature = "neural-render"), allow(unused_mut))]
        let mut names: Vec<_> = self.raw.extensionNames[..self.raw.extensionCount as usize]
            .iter()
            // SAFETY: the library fills these with string literals.
            .map(|&name| unsafe { CStr::from_ptr(name) })
            .collect();
        #[cfg(feature = "neural-render")]
        if self.workgroup_layout.workgroup_memory_explicit_layout == vk::TRUE {
            names.push(ash::khr::workgroup_memory_explicit_layout::NAME);
        }
        names
    }

    /// Adds the features to `info`, ahead of anything already chained to it.
    /// It replaces `p_enabled_features` and leaves the extension list alone.
    pub fn attach<'a>(&'a mut self, info: vk::DeviceCreateInfo<'a>) -> vk::DeviceCreateInfo<'a> {
        fn link<T>(
            node: &mut T,
            set_next: impl FnOnce(&mut T, *mut c_void),
            head: &mut *mut c_void,
        ) {
            set_next(node, *head);
            *head = std::ptr::from_mut(node).cast();
        }

        let raw = &mut *self.raw;
        let mut head = info.p_next.cast_mut();
        #[cfg(feature = "neural-render")]
        if self.workgroup_layout.workgroup_memory_explicit_layout == vk::TRUE {
            link(
                &mut *self.workgroup_layout,
                |s, next| s.p_next = next,
                &mut head,
            );
        }
        if raw.hasShaderImageAtomicInt64 {
            link(
                &mut raw.shaderImageAtomicInt64,
                |s, next| s.p_next = next,
                &mut head,
            );
        }
        if raw.hasCooperativeMatrix2 {
            link(
                &mut raw.cooperativeMatrix2,
                |s, next| s.pNext = next,
                &mut head,
            );
        }
        if raw.hasShaderFloat8 {
            link(&mut raw.shaderFloat8, |s, next| s.pNext = next, &mut head);
        }
        if raw.hasCooperativeMatrix {
            link(
                &mut raw.cooperativeMatrix,
                |s, next| s.p_next = next,
                &mut head,
            );
        }
        if raw.hasComputeDerivatives {
            link(
                &mut raw.computeDerivatives,
                |s, next| s.pNext = next,
                &mut head,
            );
        }
        link(&mut raw.vk13, |s, next| s.p_next = next, &mut head);
        link(&mut raw.vk12, |s, next| s.p_next = next, &mut head);
        link(&mut raw.vk11, |s, next| s.p_next = next, &mut head);

        let mut info = info.enabled_features(&raw.core10);
        info.p_next = head;
        info
    }
}
