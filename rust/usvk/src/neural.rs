use crate::{Error, Image, NrMode, NrStyle, NrTier, Result};
use ash::vk;
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use usvk_sys as sys;

#[derive(Clone, Debug)]
pub struct NeuralConfig {
    pub display: vk::Extent2D,
    pub mode: NrMode,
    pub tier: NrTier,
    /// Size the network runs at compared with the display. Zero picks one.
    pub model_scale: f32,
    pub temporal: bool,
    /// Holds the extracted `CC_SILVER_AARDWOLD.bin` or `CC_SMALL_FP8.bin`.
    pub model_dir: PathBuf,
    /// Compiled shaders. `None` uses the ones from the build tree, which only
    /// exist on the machine that built the crate.
    pub shader_dir: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub vectors: Image,
    /// Turns the vectors into screen widths and heights.
    pub scale: [f32; 2],
    pub depth: Option<Image>,
    pub inverted_depth: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct NeuralFrame {
    pub input: Image,
    /// May be the same image as `input`.
    pub output: Image,
    pub input_is_linear: bool,
    /// Without it, a temporal renderer has no movement to follow.
    pub motion: Option<Motion>,
    /// From 0, no change, to 1.
    pub intensity: f32,
    pub style: NrStyle,
    pub reset: bool,
}

/// DLSS 5 Neural Rendering: reworks the finished picture, after tone mapping.
pub struct NeuralRenderer {
    context: *mut sys::UsVkNrContext,
}

impl NeuralRenderer {
    /// # Safety
    /// As for [`Upscaler::new`](crate::Upscaler::new).
    pub unsafe fn new(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: &ash::Device,
        queue: vk::Queue,
        queue_family: u32,
        config: &NeuralConfig,
    ) -> Result<Self> {
        let model_dir = c_path(&config.model_dir)?;
        let shader_dir = config.shader_dir.as_deref().map(c_path).transpose()?;
        let mut capabilities = sys::UsVkNrCapabilities::default();
        Error::check(sys::usvkNrQueryCapabilities(
            instance.handle(),
            physical_device,
            &mut capabilities,
        ))?;
        let info = sys::UsVkNrCreateInfo {
            instance: instance.handle(),
            getInstanceProcAddr: None,
            getDeviceProcAddr: None,
            physicalDevice: physical_device,
            device: device.handle(),
            queue,
            queueFamilyIndex: queue_family,
            displayWidth: config.display.width,
            displayHeight: config.display.height,
            model: config.mode.to_raw(),
            preferredTier: config.tier.to_raw(),
            modelScale: config.model_scale,
            enableTemporal: config.temporal,
            enableBufferDeviceAddress: false,
            modelDir: model_dir.as_ptr(),
            shaderDir: shader_dir
                .as_ref()
                .map_or(std::ptr::null(), |path| path.as_ptr()),
            assetLoader: std::ptr::null(),
        };
        let mut context = std::ptr::null_mut();
        let mut message = [0; 512];
        let result = sys::usvkNrCreate(
            &info,
            &mut context,
            message.as_mut_ptr(),
            message.len() as u32,
        );
        if let Err(error) = Error::check(result) {
            let message = crate::field_text(&message);
            return Err(if message.is_empty() {
                error
            } else {
                Error::Message(message)
            });
        }
        if context.is_null() {
            return Err(Error::Internal);
        }
        Ok(Self { context })
    }

    /// # Safety
    /// As for [`Upscaler::dispatch`](crate::Upscaler::dispatch).
    pub unsafe fn dispatch(
        &mut self,
        command_buffer: vk::CommandBuffer,
        frame: &NeuralFrame,
    ) -> Result<()> {
        let mut desc = sys::UsVkNrDispatchDesc {
            commandBuffer: command_buffer,
            colorInput: frame.input.image,
            colorInputView: frame.input.view,
            inputLayout: frame.input.layout,
            colorOutput: frame.output.image,
            colorOutputView: frame.output.view,
            outputLayout: frame.output.layout,
            inputIsLinear: frame.input_is_linear,
            intensity: frame.intensity,
            style: frame.style.to_raw(),
            reset: frame.reset,
            ..Default::default()
        };
        if let Some(motion) = &frame.motion {
            desc.useTemporal = true;
            desc.motionImage = motion.vectors.image;
            desc.motionFormat = motion.vectors.format;
            desc.motionWidth = motion.vectors.extent.width;
            desc.motionHeight = motion.vectors.extent.height;
            desc.motionLayout = motion.vectors.layout;
            [desc.motionScaleX, desc.motionScaleY] = motion.scale;
            if let Some(depth) = &motion.depth {
                desc.depthImage = depth.image;
                desc.depthFormat = depth.format;
                desc.depthLayout = depth.layout;
                desc.depthInverted = motion.inverted_depth;
            }
        }
        Error::check(sys::usvkNrDispatch(self.context, &desc))
    }

    pub fn active_tier(&self) -> Option<NrTier> {
        // SAFETY: the context is live.
        NrTier::from_raw(unsafe { sys::usvkNrGetActiveTier(self.context) })
    }

    /// The size the network runs at.
    pub fn model_extent(&self) -> vk::Extent2D {
        let mut extent = vk::Extent2D::default();
        // SAFETY: the context is live and the pointers valid.
        unsafe {
            sys::usvkNrGetModelExtent(self.context, &mut extent.width, &mut extent.height);
        }
        extent
    }

    pub fn last_gpu_ms(&self) -> f32 {
        // SAFETY: the context is live.
        unsafe { sys::usvkNrGetLastGpuMs(self.context) }
    }
}

impl Drop for NeuralRenderer {
    fn drop(&mut self) {
        // SAFETY: as for `Upscaler`.
        unsafe { sys::usvkNrDestroy(self.context) };
    }
}

impl NrTier {
    pub fn label(self) -> &'static str {
        // SAFETY: takes any tier and returns a string literal.
        let name: *const std::ffi::c_char = unsafe { sys::usvkNrGetTierName(self.to_raw()) };
        if name.is_null() {
            return "";
        }
        // SAFETY: as above.
        unsafe { CStr::from_ptr(name) }.to_str().unwrap_or_default()
    }
}

fn c_path(path: &Path) -> Result<CString> {
    let text = path.to_str().ok_or(Error::InvalidArgument)?;
    CString::new(text).map_err(|_| Error::InvalidArgument)
}
