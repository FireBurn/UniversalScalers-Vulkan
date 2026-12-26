//! Upscales a picture on a real GPU:
//! `cargo test -p usvk --test gpu -- --ignored --nocapture`.
//! `USVK_TEST_GPU` picks the GPU by position; the default is the first.

use ash::vk;
use std::sync::atomic::{AtomicU32, Ordering};
use usvk::{
    jitter_offset, jitter_phase_count, DeviceFeatures, GpuCapabilities, Image, Scaler,
    UpscaleFrame, Upscaler, UpscalerConfig,
};

const RENDER: vk::Extent2D = vk::Extent2D {
    width: 320,
    height: 180,
};
const OUTPUT: vk::Extent2D = vk::Extent2D {
    width: 480,
    height: 270,
};
const COLOR: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

static VALIDATION_ERRORS: AtomicU32 = AtomicU32::new(0);

unsafe extern "system" fn count_error(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _kind: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    VALIDATION_ERRORS.fetch_add(1, Ordering::Relaxed);
    eprintln!(
        "{}",
        std::ffi::CStr::from_ptr((*data).p_message).to_string_lossy()
    );
    vk::FALSE
}

struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    pool: vk::CommandPool,
    capabilities: GpuCapabilities,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
}

impl Gpu {
    unsafe fn open() -> Self {
        let entry = ash::Entry::load().expect("Vulkan loader");
        let layer = c"VK_LAYER_KHRONOS_validation";
        let validated = entry
            .enumerate_instance_layer_properties()
            .unwrap()
            .iter()
            .any(|found| found.layer_name_as_c_str() == Ok(layer));
        let (layers, extensions) = if validated {
            (
                vec![layer.as_ptr()],
                vec![ash::ext::debug_utils::NAME.as_ptr()],
            )
        } else {
            (vec![], vec![])
        };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry
            .create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app)
                    .enabled_layer_names(&layers)
                    .enabled_extension_names(&extensions),
                None,
            )
            .unwrap();
        let messenger = validated.then(|| {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
                .pfn_user_callback(Some(count_error));
            let messenger = loader.create_debug_utils_messenger(&info, None).unwrap();
            (loader, messenger)
        });

        let index = std::env::var("USVK_TEST_GPU").map_or(0, |text| text.parse().unwrap());
        let physical = instance.enumerate_physical_devices().unwrap()[index];
        let family = instance
            .get_physical_device_queue_family_properties(physical)
            .iter()
            .position(|family| {
                family
                    .queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .unwrap() as u32;

        let hardware = GpuCapabilities::query(physical).unwrap();
        println!("{} (validation {validated})", hardware.device_name());
        let mut features = DeviceFeatures::query(&instance, physical).unwrap();
        features.vulkan13().synchronization2 = vk::TRUE;
        let extensions: Vec<_> = features
            .extension_names()
            .iter()
            .map(|name| name.as_ptr())
            .collect();
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[1.0])];
        let info = features.attach(
            vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&extensions),
        );
        let device = instance.create_device(physical, &info, None).unwrap();
        let capabilities = hardware.enabled_by(&info);
        let queue = device.get_device_queue(family, 0);
        let pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )
            .unwrap();
        Self {
            _entry: entry,
            instance,
            physical,
            device,
            queue,
            family,
            pool,
            capabilities,
            messenger,
        }
    }

    unsafe fn allocate(
        &self,
        needs: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
    ) -> vk::DeviceMemory {
        let types = self
            .instance
            .get_physical_device_memory_properties(self.physical);
        let index = (0..types.memory_type_count)
            .find(|&i| {
                needs.memory_type_bits & (1 << i) != 0
                    && types.memory_types[i as usize]
                        .property_flags
                        .contains(flags)
            })
            .unwrap();
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(index);
        self.device.allocate_memory(&info, None).unwrap()
    }

    unsafe fn image(&self, format: vk::Format, extent: vk::Extent2D) -> (Image, vk::DeviceMemory) {
        self.image_for(
            format,
            extent,
            vk::ImageAspectFlags::COLOR,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        )
    }

    unsafe fn image_for(
        &self,
        format: vk::Format,
        extent: vk::Extent2D,
        aspect_mask: vk::ImageAspectFlags,
        usage: vk::ImageUsageFlags,
    ) -> (Image, vk::DeviceMemory) {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(extent.into())
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage);
        let image = self.device.create_image(&info, None).unwrap();
        let memory = self.allocate(
            self.device.get_image_memory_requirements(image),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        self.device.bind_image_memory(image, memory, 0).unwrap();
        let view = self
            .device
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask,
                        ..RANGE
                    }),
                None,
            )
            .unwrap();
        let layout = vk::ImageLayout::GENERAL;
        let image = Image {
            image,
            view,
            format,
            extent,
            layout,
        };
        (image, memory)
    }

    /// A mapped buffer that holds one output picture.
    unsafe fn staging(&self) -> (vk::Buffer, vk::DeviceMemory, &'static mut [u16]) {
        let bytes = u64::from(OUTPUT.width * OUTPUT.height) * 8;
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
        let buffer = self.device.create_buffer(&info, None).unwrap();
        let memory = self.allocate(
            self.device.get_buffer_memory_requirements(buffer),
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        self.device.bind_buffer_memory(buffer, memory, 0).unwrap();
        let mapped = self
            .device
            .map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty())
            .unwrap();
        let pixels = std::slice::from_raw_parts_mut(mapped.cast(), bytes as usize / 2);
        (buffer, memory, pixels)
    }

    unsafe fn run(&self, record: impl FnOnce(vk::CommandBuffer)) {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .command_buffer_count(1);
        let commands = self.device.allocate_command_buffers(&info).unwrap();
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        self.device
            .begin_command_buffer(commands[0], &begin)
            .unwrap();
        record(commands[0]);
        self.barrier(commands[0], &[]);
        self.device.end_command_buffer(commands[0]).unwrap();
        let submit = vk::SubmitInfo::default().command_buffers(&commands);
        self.device
            .queue_submit(self.queue, &[submit], vk::Fence::null())
            .unwrap();
        self.device.queue_wait_idle(self.queue).unwrap();
        self.device.free_command_buffers(self.pool, &commands);
    }

    unsafe fn change_layout(
        &self,
        commands: vk::CommandBuffer,
        image: &Image,
        from: vk::ImageLayout,
        to: vk::ImageLayout,
    ) {
        let aspect_mask = match image.format {
            vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
            _ => vk::ImageAspectFlags::COLOR,
        };
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(from)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask,
                ..RANGE
            });
        self.device.cmd_pipeline_barrier(
            commands,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }

    /// Waits for everything, and gives `new` images their first layout.
    unsafe fn barrier(&self, commands: vk::CommandBuffer, new: &[vk::Image]) {
        let everything = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let images: Vec<_> = new
            .iter()
            .map(|&image| {
                vk::ImageMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(image)
                    .subresource_range(RANGE)
            })
            .collect();
        self.device.cmd_pipeline_barrier(
            commands,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[everything],
            &[],
            &images,
        );
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            if let Some((loader, messenger)) = &self.messenger {
                loader.destroy_debug_utils_messenger(*messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

const RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// A picture with a different gradient in each channel, so that a flipped,
/// shifted, grey or channel-swapped result does not match. `detail` adds
/// ripples about four render pixels wide.
fn scene(x: f32, y: f32, detail: f32) -> [f32; 3] {
    let ripple = detail * ((x * 500.0).sin() + (y * 280.0).sin());
    [0.2 + 0.6 * x, 0.2 + 0.6 * y, 0.8 - 0.3 * x - 0.3 * y].map(|value| value + ripple)
}

fn draw(pixels: &mut [u16], extent: vk::Extent2D, jitter: [f32; 2], detail: f32) {
    for y in 0..extent.height {
        for x in 0..extent.width {
            let rgb = scene(
                (x as f32 + 0.5 - jitter[0]) / extent.width as f32,
                (y as f32 + 0.5 - jitter[1]) / extent.height as f32,
                detail,
            );
            let at = ((y * extent.width + x) * 4) as usize;
            for (channel, value) in rgb.iter().enumerate() {
                pixels[at + channel] = to_half(*value);
            }
            pixels[at + 3] = to_half(1.0);
        }
    }
}

/// Mean and worst difference between an output picture and the scene.
fn compare(pixels: &[u16], detail: f32) -> (f32, f32) {
    let (mut total, mut worst, mut count) = (0.0, 0.0f32, 0u32);
    const EDGE: u32 = 8;
    for y in EDGE..OUTPUT.height - EDGE {
        for x in EDGE..OUTPUT.width - EDGE {
            let expected = scene(
                (x as f32 + 0.5) / OUTPUT.width as f32,
                (y as f32 + 0.5) / OUTPUT.height as f32,
                detail,
            );
            let at = ((y * OUTPUT.width + x) * 4) as usize;
            for (channel, value) in expected.iter().enumerate() {
                let got = from_half(pixels[at + channel]);
                assert!(got.is_finite(), "{got} at {x},{y}");
                let difference = (got - value).abs();
                total += difference;
                worst = worst.max(difference);
                count += 1;
            }
        }
    }
    (total / count as f32, worst)
}

fn whole(extent: vk::Extent2D) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        })
        .image_extent(extent.into())
}

fn to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    if value < 6.2e-5 {
        return 0;
    }
    (((bits >> 23) - 112) << 10 | (bits >> 13) & 0x3ff) as u16
}

fn from_half(bits: u16) -> f32 {
    let magnitude = match (bits >> 10 & 31, bits & 0x3ff) {
        (0, mantissa) => f32::from(mantissa) * 2f32.powi(-24),
        (31, _) => f32::NAN,
        (exponent, mantissa) => {
            f32::from_bits((u32::from(exponent) + 112) << 23 | u32::from(mantissa) << 13)
        }
    };
    if bits & 0x8000 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Mean and worst difference between the upscaled picture and the scene.
unsafe fn upscale(
    gpu: &Gpu,
    scaler: Scaler,
    frames: u64,
    detail: f32,
    jitter_sign: f32,
) -> (f32, f32) {
    let device = &gpu.device;
    let (color, color_memory) = gpu.image(COLOR, RENDER);
    let (depth, depth_memory) = gpu.image(vk::Format::R32_SFLOAT, RENDER);
    let (motion, motion_memory) = gpu.image(vk::Format::R16G16_SFLOAT, RENDER);
    let (output, output_memory) = gpu.image(COLOR, OUTPUT);

    let (buffer, buffer_memory, pixels) = gpu.staging();
    let mut config = UpscalerConfig::new(scaler, RENDER, OUTPUT);
    config.hdr = true;
    config.capabilities = Some(gpu.capabilities);
    let mut upscaler = Upscaler::new(
        &gpu.instance,
        gpu.physical,
        device,
        gpu.queue,
        gpu.family,
        &config,
    )
    .unwrap_or_else(|error| panic!("{scaler:?}: {error}"));
    let status = upscaler.status().unwrap();
    assert!(status.ready, "{scaler:?}: {}", status.reason);
    assert_eq!(status.active, Some(scaler));

    let phases = jitter_phase_count(scaler, RENDER.width, OUTPUT.width);
    for index in 0..frames {
        let jitter = if scaler.needs_jitter() {
            jitter_offset(index as i32, phases).unwrap()
        } else {
            [0.0; 2]
        };
        draw(pixels, RENDER, jitter, detail);
        gpu.run(|commands| {
            if index == 0 {
                gpu.barrier(
                    commands,
                    &[color.image, depth.image, motion.image, output.image],
                );
                for (image, value) in [(depth.image, 0.5), (motion.image, 0.0), (output.image, 0.0)]
                {
                    let value = vk::ClearColorValue {
                        float32: [value; 4],
                    };
                    let layout = vk::ImageLayout::GENERAL;
                    device.cmd_clear_color_image(commands, image, layout, &value, &[RANGE]);
                }
            }
            device.cmd_copy_buffer_to_image(
                commands,
                buffer,
                color.image,
                vk::ImageLayout::GENERAL,
                &[whole(RENDER)],
            );
            gpu.barrier(commands, &[]);
            let mut frame = UpscaleFrame::new(color, output);
            frame.depth = Some(depth);
            frame.motion_vectors = Some(motion);
            frame.jitter = jitter.map(|offset| offset * jitter_sign);
            frame.reset = index == 0;
            frame.index = index;
            frame.slot = (index % 2) as u32;
            upscaler.dispatch(commands, &frame).unwrap();
        });
        upscaler.retire_frame(index).unwrap();
    }
    gpu.run(|commands| {
        gpu.barrier(commands, &[]);
        device.cmd_copy_image_to_buffer(
            commands,
            output.image,
            vk::ImageLayout::GENERAL,
            buffer,
            &[whole(OUTPUT)],
        );
    });

    let result = compare(pixels, detail);

    drop(upscaler);
    device.destroy_buffer(buffer, None);
    device.free_memory(buffer_memory, None);
    for (image, memory) in [
        (color, color_memory),
        (depth, depth_memory),
        (motion, motion_memory),
        (output, output_memory),
    ] {
        device.destroy_image_view(image.view, None);
        device.destroy_image(image.image, None);
        device.free_memory(memory, None);
    }
    result
}

#[test]
#[ignore = "needs a GPU"]
fn upscaled_pictures_match_the_scene() {
    unsafe {
        let gpu = Gpu::open();
        let mut wrong = Vec::new();
        for scaler in [Scaler::Nis, Scaler::Sgsr2, Scaler::Fsr3] {
            let support = gpu.capabilities.scaler(scaler, None);
            if !support.available {
                println!("{}: skipped, {}", scaler.label(), support.reason);
                continue;
            }
            let (mean, worst) = upscale(&gpu, scaler, 24, 0.0, 1.0);
            println!("{}: mean error {mean:.4}, worst {worst:.4}", scaler.label());
            if mean > 0.01 || worst > 0.05 {
                wrong.push(scaler);
            }
        }
        for scaler in [Scaler::Sgsr2, Scaler::Fsr3] {
            let (first, _) = upscale(&gpu, scaler, 1, 0.1, 1.0);
            let (right, _) = upscale(&gpu, scaler, 64, 0.1, 1.0);
            let (reversed, _) = upscale(&gpu, scaler, 64, 0.1, -1.0);
            println!(
                "{}: fine detail {first:.4}, after 64 frames {right:.4}, jitter reversed {reversed:.4}",
                scaler.label()
            );
            assert!(right < reversed, "{scaler:?} takes the opposite jitter");
            assert!(right < first, "{scaler:?} loses detail over time");
        }
        assert!(wrong.is_empty(), "wrong picture from {wrong:?}");
        assert_eq!(
            VALIDATION_ERRORS.load(Ordering::Relaxed),
            0,
            "validation errors"
        );
    }
}

/// The formats and layout a renderer most likely has to hand.
#[test]
#[ignore = "needs a GPU"]
fn scalers_take_ordinary_attachments() {
    unsafe {
        let gpu = Gpu::open();
        let device = &gpu.device;
        let sampled = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        for scaler in [Scaler::Nis, Scaler::Sgsr2, Scaler::Fsr3] {
            for format in [vk::Format::B8G8R8A8_SRGB, vk::Format::R8G8B8A8_UNORM] {
                let (mut color, color_memory) =
                    gpu.image_for(format, RENDER, vk::ImageAspectFlags::COLOR, sampled);
                let (mut depth, depth_memory) = gpu.image_for(
                    vk::Format::D32_SFLOAT,
                    RENDER,
                    vk::ImageAspectFlags::DEPTH,
                    sampled,
                );
                let (mut motion, motion_memory) = gpu.image_for(
                    vk::Format::R16G16_SFLOAT,
                    RENDER,
                    vk::ImageAspectFlags::COLOR,
                    sampled,
                );
                let (output, output_memory) = gpu.image(COLOR, OUTPUT);
                let (buffer, buffer_memory, pixels) = gpu.staging();
                let config = UpscalerConfig::new(scaler, RENDER, OUTPUT);
                let mut upscaler = Upscaler::new(
                    &gpu.instance,
                    gpu.physical,
                    device,
                    gpu.queue,
                    gpu.family,
                    &config,
                )
                .unwrap();
                let red = [0.8, 0.2, 0.2, 1.0];
                let general = vk::ImageLayout::GENERAL;
                let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                gpu.run(|commands| {
                    gpu.barrier(commands, &[color.image, motion.image, output.image]);
                    gpu.change_layout(commands, &depth, vk::ImageLayout::UNDEFINED, general);
                    for (image, float32) in [(color.image, red), (motion.image, [0.0; 4])] {
                        let value = vk::ClearColorValue { float32 };
                        device.cmd_clear_color_image(commands, image, general, &value, &[RANGE]);
                    }
                    let far = vk::ClearDepthStencilValue {
                        depth: 0.5,
                        stencil: 0,
                    };
                    let range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        ..RANGE
                    };
                    device.cmd_clear_depth_stencil_image(
                        commands,
                        depth.image,
                        general,
                        &far,
                        &[range],
                    );
                    for image in [&mut color, &mut depth, &mut motion] {
                        gpu.change_layout(commands, image, general, read);
                        image.layout = read;
                    }
                });
                for index in 1..4 {
                    gpu.run(|commands| {
                        let mut frame = UpscaleFrame::new(color, output);
                        frame.depth = Some(depth);
                        frame.motion_vectors = Some(motion);
                        frame.reset = index == 1;
                        frame.index = index;
                        frame.slot = (index % 2) as u32;
                        upscaler
                            .dispatch(commands, &frame)
                            .unwrap_or_else(|error| panic!("{scaler:?} {format:?}: {error}"));
                    });
                    upscaler.retire_frame(index).unwrap();
                }
                gpu.run(|commands| {
                    let copy = [whole(OUTPUT)];
                    device.cmd_copy_image_to_buffer(commands, output.image, general, buffer, &copy);
                });
                let middle = ((OUTPUT.height / 2 * OUTPUT.width + OUTPUT.width / 2) * 4) as usize;
                for (channel, expected) in red.iter().take(3).enumerate() {
                    let got = from_half(pixels[middle + channel]);
                    assert!(
                        (got - expected).abs() < 0.02,
                        "{scaler:?} {format:?}: channel {channel} is {got}, not {expected}"
                    );
                }
                drop(upscaler);
                device.destroy_buffer(buffer, None);
                device.free_memory(buffer_memory, None);
                for (image, memory) in [
                    (color, color_memory),
                    (depth, depth_memory),
                    (motion, motion_memory),
                    (output, output_memory),
                ] {
                    device.destroy_image_view(image.view, None);
                    device.destroy_image(image.image, None);
                    device.free_memory(memory, None);
                }
            }
        }
        assert_eq!(
            VALIDATION_ERRORS.load(Ordering::Relaxed),
            0,
            "validation errors"
        );
    }
}

/// Needs `USVK_TEST_MODELS`, the directory with the extracted weights.
#[cfg(feature = "neural-render")]
#[test]
#[ignore = "needs a GPU and extracted models"]
fn neural_rendering_keeps_the_picture_recognisable() {
    use usvk::{NeuralConfig, NeuralFrame, NeuralRenderer, NrMode, NrStyle, NrTier};
    let models = std::env::var_os("USVK_TEST_MODELS").expect("set USVK_TEST_MODELS");
    unsafe {
        let gpu = Gpu::open();
        let (color, color_memory) = gpu.image(COLOR, OUTPUT);
        let (output, output_memory) = gpu.image(COLOR, OUTPUT);
        let (buffer, buffer_memory, pixels) = gpu.staging();
        let config = NeuralConfig {
            display: OUTPUT,
            mode: NrMode::Auto,
            tier: NrTier::Auto,
            model_scale: 1.0,
            temporal: false,
            model_dir: models.into(),
            shader_dir: None,
        };
        let mut renderer = NeuralRenderer::new(
            &gpu.instance,
            gpu.physical,
            &gpu.device,
            gpu.queue,
            gpu.family,
            &config,
        )
        .unwrap();
        println!(
            "{:?} at {:?}",
            renderer.active_tier(),
            renderer.model_extent()
        );

        draw(pixels, OUTPUT, [0.0; 2], 0.05);
        gpu.run(|commands| {
            gpu.barrier(commands, &[color.image, output.image]);
            let layout = vk::ImageLayout::GENERAL;
            let copy = [whole(OUTPUT)];
            gpu.device
                .cmd_copy_buffer_to_image(commands, buffer, color.image, layout, &copy);
            gpu.barrier(commands, &[]);
            let frame = NeuralFrame {
                input: color,
                output,
                input_is_linear: true,
                motion: None,
                intensity: 1.0,
                style: NrStyle::Default,
                reset: true,
            };
            renderer.dispatch(commands, &frame).unwrap();
            gpu.barrier(commands, &[]);
            gpu.device
                .cmd_copy_image_to_buffer(commands, output.image, layout, buffer, &copy);
        });
        let (mean, worst) = compare(pixels, 0.05);
        println!("changed by {mean:.4} on average, {worst:.4} at most");

        drop(renderer);
        gpu.device.destroy_buffer(buffer, None);
        gpu.device.free_memory(buffer_memory, None);
        for (image, memory) in [(color, color_memory), (output, output_memory)] {
            gpu.device.destroy_image_view(image.view, None);
            gpu.device.destroy_image(image.image, None);
            gpu.device.free_memory(memory, None);
        }
        assert!(mean > 0.0005, "the picture did not change");
        assert!(mean < 0.1, "the picture is not recognisable");
        assert_eq!(
            VALIDATION_ERRORS.load(Ordering::Relaxed),
            0,
            "validation errors"
        );
    }
}
