use crate::image::raw_extent;
use crate::{
    field_text, AssetLoader, DlssBackend, DlssPreset, Error, Fsr4Variant, GpuCapabilities, Image,
    Quality, Result, Scaler, XessVariant,
};
use ash::vk;
use usvk_sys as sys;

/// The size to render at for a given output size, or `None` for a scaler or
/// size that makes no sense. `custom_scale` is used by [`Quality::Custom`].
pub fn render_extent(
    scaler: Scaler,
    quality: Quality,
    custom_scale: f32,
    output: vk::Extent2D,
) -> Option<vk::Extent2D> {
    let mut extent = sys::UsVkExtent2D::default();
    // SAFETY: the pointer is valid for the call.
    unsafe {
        sys::usvkUpscalerGetExactRenderExtent(
            scaler.to_raw(),
            quality.to_raw(),
            custom_scale,
            raw_extent(output),
            &mut extent,
        )
    }
    .then_some(vk::Extent2D {
        width: extent.width,
        height: extent.height,
    })
}

/// How many frames the camera jitter takes to repeat.
pub fn jitter_phase_count(scaler: Scaler, render_width: u32, output_width: u32) -> i32 {
    // SAFETY: takes any values.
    unsafe { sys::usvkUpscalerGetJitterPhaseCount(scaler.to_raw(), render_width, output_width) }
}

/// The camera jitter for a frame, in render pixels from -0.5 to 0.5.
pub fn jitter_offset(frame: i32, phase_count: i32) -> Result<[f32; 2]> {
    let [mut x, mut y] = [0.0; 2];
    // SAFETY: both pointers are valid for the call.
    Error::check(unsafe { sys::usvkUpscalerGetJitterOffset(frame, phase_count, &mut x, &mut y) })?;
    Ok([x, y])
}

/// The render scale to try next to reach a target frame time.
pub fn dynamic_resolution_scale(
    frame_ms: f32,
    target_ms: f32,
    current: f32,
    limits: std::ops::RangeInclusive<f32>,
) -> f32 {
    // SAFETY: takes any values.
    unsafe {
        sys::usvkCalculateDrsScale(frame_ms, target_ms, current, *limits.start(), *limits.end())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraState {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub vertical_fov: f32,
}

/// Whether the camera jumped, so that [`UpscaleFrame::reset`] should be set.
/// The distance is judged in Quake units; scale positions to suit.
pub fn camera_cut(current: &CameraState, previous: &CameraState) -> bool {
    let raw = |camera: &CameraState| sys::UsVkTemporalCameraState {
        position: camera.position,
        forward: camera.forward,
        verticalFovRadians: camera.vertical_fov,
    };
    // SAFETY: both pointers are valid for the call.
    unsafe { sys::usvkTemporalCameraCutDetected(&raw(current), &raw(previous)) }
}

/// How to set up an [`Upscaler`]. Start from [`UpscalerConfig::new`].
#[derive(Clone)]
pub struct UpscalerConfig {
    pub scaler: Scaler,
    pub quality: Quality,
    pub max_render: vk::Extent2D,
    pub max_output: vk::Extent2D,
    pub color_format: vk::Format,
    /// Color is linear and may exceed 1.
    pub hdr: bool,
    pub inverted_depth: bool,
    pub infinite_depth: bool,
    pub auto_exposure: bool,
    /// Allows [`UpscaleFrame::sharpness`] to have an effect.
    pub sharpening: bool,
    pub debug_checking: bool,
    pub reactive_mask: bool,
    pub fsr4_variant: Fsr4Variant,
    pub xess_variant: XessVariant,
    pub dlss_backend: DlssBackend,
    pub dlss_preset: DlssPreset,
    pub frames_in_flight: u32,
    pub assets: Option<AssetLoader>,
    /// From [`GpuCapabilities::enabled_by`]. Without it the library assumes
    /// the device was created with everything the GPU supports.
    pub capabilities: Option<GpuCapabilities>,
}

impl UpscalerConfig {
    pub fn new(scaler: Scaler, max_render: vk::Extent2D, max_output: vk::Extent2D) -> Self {
        Self {
            scaler,
            quality: Quality::Quality,
            max_render,
            max_output,
            color_format: vk::Format::R16G16B16A16_SFLOAT,
            hdr: false,
            inverted_depth: false,
            infinite_depth: false,
            auto_exposure: false,
            sharpening: false,
            debug_checking: false,
            reactive_mask: false,
            fsr4_variant: Fsr4Variant::Auto,
            xess_variant: XessVariant::Auto,
            dlss_backend: DlssBackend::Auto,
            dlss_preset: DlssPreset::Auto,
            frames_in_flight: 2,
            assets: None,
            capabilities: None,
        }
    }

    fn flags(&self) -> u32 {
        [
            (self.hdr, sys::USVK_UPSCALER_FLAG_HDR_INPUT),
            (self.inverted_depth, sys::USVK_UPSCALER_FLAG_INVERTED_DEPTH),
            (self.infinite_depth, sys::USVK_UPSCALER_FLAG_INFINITE_DEPTH),
            (self.auto_exposure, sys::USVK_UPSCALER_FLAG_AUTO_EXPOSURE),
            (self.sharpening, sys::USVK_UPSCALER_FLAG_ENABLE_SHARPENING),
            (self.debug_checking, sys::USVK_UPSCALER_FLAG_DEBUG_CHECKING),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .fold(0, |flags, (_, flag)| flags | flag)
    }
}

/// One frame for [`Upscaler::dispatch`]. Start from [`UpscaleFrame::new`].
#[derive(Clone, Copy, Debug)]
pub struct UpscaleFrame {
    pub color: Image,
    pub output: Image,
    /// Required by every scaler except [`Scaler::Nis`].
    pub depth: Option<Image>,
    /// Where each pixel was in the previous frame, less where it is now.
    /// Required by every scaler except [`Scaler::Nis`].
    pub motion_vectors: Option<Image>,
    pub exposure: Option<Image>,
    pub reactive_mask: Option<Image>,
    pub transparency: Option<Image>,
    /// How far the picture was moved, in render pixels: right and down are
    /// positive. Take it from [`jitter_offset`] and draw the frame with it.
    pub jitter: [f32; 2],
    /// Turns motion vectors into render pixels. Zero means they are in screen
    /// widths and heights.
    pub motion_scale: [f32; 2],
    pub camera_near: f32,
    pub camera_far: f32,
    pub vertical_fov: f32,
    pub view_space_to_metres: f32,
    pub frame_time_ms: f32,
    pub pre_exposure: f32,
    pub sharpness: f32,
    /// Forgets earlier frames: set it on the first frame and on camera cuts.
    pub reset: bool,
    /// Must rise by one each frame.
    pub index: u64,
    /// Which of the frames in flight this is.
    pub slot: u32,
}

impl UpscaleFrame {
    pub fn new(color: Image, output: Image) -> Self {
        Self {
            color,
            output,
            depth: None,
            motion_vectors: None,
            exposure: None,
            reactive_mask: None,
            transparency: None,
            jitter: [0.0; 2],
            motion_scale: [0.0; 2],
            camera_near: 0.1,
            camera_far: 1000.0,
            vertical_fov: 1.0,
            view_space_to_metres: 1.0,
            frame_time_ms: 16.667,
            pre_exposure: 1.0,
            sharpness: 0.0,
            reset: false,
            index: 0,
            slot: 0,
        }
    }
}

/// What an [`Upscaler`] ended up using.
#[derive(Clone, Debug)]
pub struct UpscalerStatus {
    pub active: Option<Scaler>,
    pub fsr4_variant: Option<Fsr4Variant>,
    pub xess_variant: Option<XessVariant>,
    pub dlss_backend: Option<DlssBackend>,
    pub ready: bool,
    pub used_fallback: bool,
    pub reason: String,
}

/// A scaler set up on a device. Dropping it destroys its Vulkan objects.
pub struct Upscaler {
    context: *mut sys::UsVkUpscalerContext,
    // The context points at the loader and uses it when destroyed.
    _assets: Option<AssetLoader>,
}

impl Upscaler {
    /// # Safety
    /// The handles must be live and belong together. `device` must have been
    /// created with the features the scaler needs, and must outlive the
    /// `Upscaler`. The GPU must have finished all work recorded by it before
    /// it is dropped.
    pub unsafe fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        queue: vk::Queue,
        queue_family: u32,
        config: &UpscalerConfig,
    ) -> Result<Self> {
        let assets = config.assets.clone();
        let info = sys::UsVkUpscalerCreateInfo {
            instance: instance.handle(),
            physicalDevice: physical_device,
            device: device.handle(),
            graphicsQueue: queue,
            queueFamilyIndex: queue_family,
            getInstanceProcAddr: None,
            getDeviceProcAddr: Some(instance.fp_v1_0().get_device_proc_addr),
            scaler: config.scaler.to_raw(),
            quality: config.quality.to_raw(),
            maxRenderExtent: raw_extent(config.max_render),
            maxOutputExtent: raw_extent(config.max_output),
            colorFormat: config.color_format,
            flags: config.flags(),
            fsr4Variant: config.fsr4_variant.to_raw(),
            xessVariant: config.xess_variant.to_raw(),
            dlssBackend: config.dlss_backend.to_raw(),
            dlssPreset: config.dlss_preset.to_raw(),
            useReactiveMask: config.reactive_mask,
            frameSlots: config.frames_in_flight,
            assetLoader: assets
                .as_ref()
                .map_or(std::ptr::null(), AssetLoader::as_ptr),
            capabilities: config
                .capabilities
                .as_ref()
                .map_or(std::ptr::null(), |capabilities| &capabilities.raw),
            settings: std::ptr::null(),
            errorText: std::ptr::null_mut(),
            errorTextSize: 0,
            reserved: Default::default(),
        };
        let mut context = std::ptr::null_mut();
        Error::check(sys::usvkUpscalerCreate(&info, &mut context))?;
        if context.is_null() {
            return Err(Error::Internal);
        }
        Ok(Self {
            context,
            _assets: assets,
        })
    }

    /// Records the upscale. Images are left for the caller to transition.
    ///
    /// # Safety
    /// `command_buffer` must be recording, outside a render pass, for the
    /// queue family given to [`Upscaler::new`]. The images must be live until
    /// the GPU has finished, and in the layouts given.
    pub unsafe fn dispatch(
        &mut self,
        command_buffer: vk::CommandBuffer,
        frame: &UpscaleFrame,
    ) -> Result<()> {
        let float2 = |[x, y]: [f32; 2]| sys::UsVkFloat2 { x, y };
        let desc = sys::UsVkUpscalerDispatchDesc {
            commandBuffer: command_buffer,
            color: frame.color.to_raw()?,
            depth: Image::optional(frame.depth)?,
            motionVectors: Image::optional(frame.motion_vectors)?,
            exposure: Image::optional(frame.exposure)?,
            reactiveMask: Image::optional(frame.reactive_mask)?,
            transparencyAndComposition: Image::optional(frame.transparency)?,
            output: frame.output.to_raw()?,
            renderSize: raw_extent(frame.color.extent),
            outputSize: raw_extent(frame.output.extent),
            jitterOffset: float2(frame.jitter),
            motionVectorScale: float2(frame.motion_scale),
            cameraNear: frame.camera_near,
            cameraFar: frame.camera_far,
            cameraFovVerticalRadians: frame.vertical_fov,
            viewSpaceToMeters: frame.view_space_to_metres,
            frameTimeMilliseconds: frame.frame_time_ms,
            preExposure: frame.pre_exposure,
            sharpness: frame.sharpness,
            reset: frame.reset,
            frameIndex: frame.index,
            frameSlot: frame.slot,
            whiteLevel: 0.0,
            settings: std::ptr::null(),
            errorText: std::ptr::null_mut(),
            errorTextSize: 0,
            reserved: Default::default(),
        };
        Error::check(sys::usvkUpscalerDispatch(self.context, &desc))
    }

    /// Frees what a finished frame was using.
    ///
    /// # Safety
    /// The GPU must have finished every frame up to and including `index`.
    pub unsafe fn retire_frame(&mut self, index: u64) -> Result<()> {
        Error::check(sys::usvkUpscalerRetireFrame(self.context, index))
    }

    pub fn status(&self) -> Result<UpscalerStatus> {
        let mut raw = sys::UsVkUpscalerStatus::default();
        // SAFETY: the context is live and the pointer valid.
        Error::check(unsafe { sys::usvkUpscalerGetStatus(self.context, &mut raw) })?;
        Ok(UpscalerStatus {
            active: Scaler::from_raw(raw.activeScaler),
            fsr4_variant: Fsr4Variant::from_raw(raw.resolvedFsr4Variant),
            xess_variant: XessVariant::from_raw(raw.resolvedXessVariant),
            dlss_backend: DlssBackend::from_raw(raw.resolvedDlssBackend),
            ready: raw.ready,
            used_fallback: raw.usedFallback,
            reason: field_text(&raw.reason),
        })
    }

    /// Bytes in use on the GPU and the host.
    pub fn memory_usage(&self) -> Result<(u64, u64)> {
        let [mut device, mut host] = [0; 2];
        // SAFETY: the context is live and the pointers valid.
        Error::check(unsafe {
            sys::usvkUpscalerGetMemoryUsage(self.context, &mut device, &mut host)
        })?;
        Ok((device, host))
    }
}

impl Drop for Upscaler {
    fn drop(&mut self) {
        // SAFETY: `new` made the context, and its contract says the device is
        // live and the GPU has finished.
        unsafe { sys::usvkUpscalerDestroy(self.context) };
    }
}
