use crate::catalog::catalog_enum;
use crate::{AssetLoader, Error, Result};
use ash::vk;
use usvk_sys as sys;

catalog_enum!(FrameGenBackend: UsVkFrameGenBackend {
    Fsr3 = USVK_FRAMEGEN_BACKEND_FSR3,
    Fsr4Ml = USVK_FRAMEGEN_BACKEND_FSR4_ML,
    Dlss = USVK_FRAMEGEN_BACKEND_DLSS,
    Xess = USVK_FRAMEGEN_BACKEND_XESS,
});
catalog_enum!(FrameGenChoice: UsVkFrameGenChoice {
    /// The generator made for the upscaler, otherwise FSR 3.
    Auto = USVK_FRAMEGEN_CHOICE_AUTO,
    Fsr3 = USVK_FRAMEGEN_CHOICE_FSR3,
    Fsr4Ml = USVK_FRAMEGEN_CHOICE_FSR4_ML,
    Dlss = USVK_FRAMEGEN_CHOICE_DLSS,
    Xess = USVK_FRAMEGEN_CHOICE_XESS,
});

impl FrameGenBackend {
    /// The most frames it can show for each one rendered.
    pub fn max_multiplier(self) -> u32 {
        // SAFETY: the call takes no pointers.
        unsafe { sys::usvkFrameGenMaxMultiplier(self.to_raw()) }
    }

    /// Whether the colour and output images may have this format.
    pub fn accepts_format(self, format: vk::Format) -> bool {
        // SAFETY: the call takes no pointers.
        unsafe { sys::usvkFrameGenAcceptsFormat(self.to_raw(), format) }
    }
}
catalog_enum!(FrameGenTransfer: UsVkFrameGenTransferFunction {
    Srgb = USVK_FRAMEGEN_TRANSFER_SRGB,
    Gamma22 = USVK_FRAMEGEN_TRANSFER_GAMMA22,
    Pq = USVK_FRAMEGEN_TRANSFER_PQ,
    ScRgb = USVK_FRAMEGEN_TRANSFER_SCRGB,
});

#[derive(Clone)]
pub struct FrameGenConfig {
    pub backend: FrameGenBackend,
    pub max_render: vk::Extent2D,
    pub display: vk::Extent2D,
    pub color_format: vk::Format,
    pub async_compute: bool,
    pub inverted_depth: bool,
    pub display_size_motion_vectors: bool,
    pub jittered_motion_vectors: bool,
    /// Colour images hold linear light, not display-encoded values.
    pub linear_color: bool,
    /// There is only the finished picture. `depth`, `motion_vectors` and `camera` are ignored,
    /// and can be `Default::default()`.
    pub color_only: bool,
    pub assets: Option<AssetLoader>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameGenImage {
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub layout: vk::ImageLayout,
    /// The usage the image was created with.
    pub usage: vk::ImageUsageFlags,
}

impl FrameGenImage {
    fn to_raw(self) -> sys::UsVkFrameGenImage {
        sys::UsVkFrameGenImage {
            image: self.image,
            format: self.format,
            width: self.extent.width,
            height: self.extent.height,
            layout: self.layout,
            usage: self.usage,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameGenCamera {
    pub near: f32,
    pub far: f32,
    pub vertical_fov: f32,
    pub view_space_to_metres: f32,
    pub position: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub forward: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct FrameGenColor {
    pub transfer: FrameGenTransfer,
    pub min_luminance: f32,
    pub max_luminance: f32,
}

/// The inputs drawn at render size, for [`FrameGenerator::prepare`].
#[derive(Clone, Copy, Debug)]
pub struct FrameGenPrepare {
    pub index: u64,
    pub render: vk::Extent2D,
    pub jitter: [f32; 2],
    /// Turns motion vectors into render pixels.
    pub motion_scale: [f32; 2],
    pub frame_time_ms: f32,
    pub camera: FrameGenCamera,
    pub color_space: FrameGenColor,
    pub reset: bool,
    pub color: Option<FrameGenImage>,
    pub depth: FrameGenImage,
    pub motion_vectors: FrameGenImage,
}

/// The finished frame, for [`FrameGenerator::dispatch`].
#[derive(Clone, Copy, Debug)]
pub struct FrameGenDispatch {
    pub index: u64,
    pub display: vk::Extent2D,
    /// The part of the screen to interpolate.
    pub area: vk::Rect2D,
    pub frame_time_ms: f32,
    pub camera: FrameGenCamera,
    pub color_space: FrameGenColor,
    pub reset: bool,
    pub color: FrameGenImage,
    pub output: FrameGenImage,
    pub distortion: Option<FrameGenImage>,
    /// Where to generate, from the previous frame (0) to this one (1); 0 means
    /// halfway. DLSS can be dispatched several times for each prepared frame.
    pub phase: f32,
}

/// Makes a frame between the last two. Presenting it at the right time is up
/// to the caller; the pacing helpers are in [`sys`](crate::sys).
pub struct FrameGenerator {
    context: *mut sys::UsVkFrameGenContext,
    _assets: Option<AssetLoader>,
}

impl FrameGenerator {
    /// # Safety
    /// As for [`Upscaler::new`](crate::Upscaler::new).
    pub unsafe fn new(
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        config: &FrameGenConfig,
    ) -> Result<Self> {
        let assets = config.assets.clone();
        let flags = [
            (config.async_compute, sys::USVK_FRAMEGEN_FLAG_ASYNC_WORKLOAD),
            (
                config.inverted_depth,
                sys::USVK_FRAMEGEN_FLAG_DEPTH_INVERTED,
            ),
            (
                config.display_size_motion_vectors,
                sys::USVK_FRAMEGEN_FLAG_DISPLAY_RES_MOTION_VECTORS,
            ),
            (
                config.jittered_motion_vectors,
                sys::USVK_FRAMEGEN_FLAG_MV_JITTER_CANCELLATION,
            ),
            (config.linear_color, sys::USVK_FRAMEGEN_FLAG_LINEAR_COLOR),
            (config.color_only, sys::USVK_FRAMEGEN_FLAG_COLOR_ONLY),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .fold(0, |flags, (_, flag)| flags | flag);
        let info = sys::UsVkFrameGenCreateInfo {
            physicalDevice: physical_device,
            device: device.handle(),
            instance: vk::Instance::null(),
            getInstanceProcAddr: None,
            getDeviceProcAddr: None,
            maxRenderWidth: config.max_render.width,
            maxRenderHeight: config.max_render.height,
            displayWidth: config.display.width,
            displayHeight: config.display.height,
            colorFormat: config.color_format,
            flags,
            backend: config.backend.to_raw(),
            assetLoader: assets
                .as_ref()
                .map_or(std::ptr::null(), AssetLoader::as_ptr),
            errorText: std::ptr::null_mut(),
            errorTextSize: 0,
            reserved: Default::default(),
        };
        let mut context = std::ptr::null_mut();
        Error::check(sys::usvkFrameGenCreate(&info, &mut context))?;
        if context.is_null() {
            return Err(Error::Internal);
        }
        Ok(Self {
            context,
            _assets: assets,
        })
    }

    /// Records the work that needs depth and motion.
    ///
    /// # Safety
    /// As for [`Upscaler::dispatch`](crate::Upscaler::dispatch).
    pub unsafe fn prepare(
        &mut self,
        command_buffer: vk::CommandBuffer,
        frame: &FrameGenPrepare,
    ) -> Result<()> {
        let camera = &frame.camera;
        let desc = sys::UsVkFrameGenPrepareDesc {
            commandBuffer: command_buffer,
            frameIndex: frame.index,
            renderWidth: frame.render.width,
            renderHeight: frame.render.height,
            jitterOffsetX: frame.jitter[0],
            jitterOffsetY: frame.jitter[1],
            motionVectorScaleX: frame.motion_scale[0],
            motionVectorScaleY: frame.motion_scale[1],
            frameTimeMilliseconds: frame.frame_time_ms,
            cameraNear: camera.near,
            cameraFar: camera.far,
            viewSpaceToMeters: camera.view_space_to_metres,
            cameraVerticalFovRadians: camera.vertical_fov,
            cameraPosition: camera.position,
            cameraUp: camera.up,
            cameraRight: camera.right,
            cameraForward: camera.forward,
            transferFunction: frame.color_space.transfer.to_raw(),
            minLuminance: frame.color_space.min_luminance,
            maxLuminance: frame.color_space.max_luminance,
            reset: frame.reset,
            color: frame.color.map(FrameGenImage::to_raw).unwrap_or_default(),
            depth: frame.depth.to_raw(),
            motionVectors: frame.motion_vectors.to_raw(),
            reserved: Default::default(),
        };
        Error::check(sys::usvkFrameGenPrepare(self.context, &desc))
    }

    /// Records the interpolated frame into `frame.output`.
    ///
    /// # Safety
    /// As for [`Upscaler::dispatch`](crate::Upscaler::dispatch).
    pub unsafe fn dispatch(
        &mut self,
        command_buffer: vk::CommandBuffer,
        frame: &FrameGenDispatch,
    ) -> Result<()> {
        let (Ok(x), Ok(y)) = (
            u32::try_from(frame.area.offset.x),
            u32::try_from(frame.area.offset.y),
        ) else {
            return Err(Error::InvalidArgument);
        };
        let desc = sys::UsVkFrameGenDispatchDesc {
            commandBuffer: command_buffer,
            frameIndex: frame.index,
            displayWidth: frame.display.width,
            displayHeight: frame.display.height,
            interpolationX: x,
            interpolationY: y,
            interpolationWidth: frame.area.extent.width,
            interpolationHeight: frame.area.extent.height,
            frameTimeMilliseconds: frame.frame_time_ms,
            cameraNear: frame.camera.near,
            cameraFar: frame.camera.far,
            viewSpaceToMeters: frame.camera.view_space_to_metres,
            cameraVerticalFovRadians: frame.camera.vertical_fov,
            transferFunction: frame.color_space.transfer.to_raw(),
            minLuminance: frame.color_space.min_luminance,
            maxLuminance: frame.color_space.max_luminance,
            reset: frame.reset,
            color: frame.color.to_raw(),
            output: frame.output.to_raw(),
            distortionField: frame
                .distortion
                .map(FrameGenImage::to_raw)
                .unwrap_or_default(),
            interpolationPhase: frame.phase,
            reserved: Default::default(),
        };
        Error::check(sys::usvkFrameGenDispatch(self.context, &desc))
    }

    /// # Safety
    /// The GPU must have finished every frame up to and including `index`.
    pub unsafe fn retire_frame(&mut self, index: u64) -> Result<()> {
        Error::check(sys::usvkFrameGenRetireFrame(self.context, index))
    }

    /// Total bytes in use, and how many of them could be shared.
    pub fn memory_usage(&self) -> Result<(u64, u64)> {
        let [mut total, mut aliasable] = [0; 2];
        // SAFETY: the context is live and the pointers valid.
        Error::check(unsafe {
            sys::usvkFrameGenGetMemoryUsage(self.context, &mut total, &mut aliasable)
        })?;
        Ok((total, aliasable))
    }
}

impl Drop for FrameGenerator {
    fn drop(&mut self) {
        // SAFETY: as for `Upscaler`.
        unsafe { sys::usvkFrameGenDestroy(self.context) };
    }
}
