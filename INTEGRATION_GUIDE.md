# UniversalScalers-Vulkan v2.0.0 Integration Guide

## 1. CMake Submodule Integration

```cmake
add_subdirectory(extern/UniversalScalers-Vulkan EXCLUDE_FROM_ALL)
target_link_libraries(my_renderer PRIVATE UniversalScalers::Vulkan)
# Or in a UI/config target without Vulkan:
target_link_libraries(my_ui PRIVATE UniversalScalers::Catalog)
```

## 2. Device Feature Setup (`VkDevice` Creation)

Query the exact extensions and feature structs required by all scalers on the selected `VkPhysicalDevice`:

```c
UsVkRequiredDeviceFeatures req;
usvkQueryRequiredDeviceFeatures(physicalDevice, &req);
```

Chain only the supported structures (`req.vk11`, `req.vk12`, `req.vk13`, optional `computeDerivatives`, `cooperativeMatrix`, `shaderFloat8`, `cooperativeMatrix2`) into `VkDeviceCreateInfo::pNext` and pass `req.extensionNames` (`req.extensionCount`). After `vkCreateDevice`, compute effective capabilities:

```c
UsVkGpuCapabilities hwCaps, caps;
usvkQueryDeviceCapabilities(physicalDevice, &hwCaps);
usvkIntersectEnabledCapabilities(&hwCaps, &deviceCreateInfo, &caps);
```

## 3. Asset Loading (`UsVkAssetLoader`)

Optional extracted assets (`fsr4_shaders/*`, `xess/xess-quality-1.xessvk`, `dlss4_models/{k,l,m}/*`, `dlssg_models/lite/*`, `xefg_models/*`, `dlss_models/CC_SILVER_AARDWOLD.bin`) are supplied via `UsVkAssetLoader` (either custom VFS callbacks or `usvkAssetLoaderInitDirectory(&loader, "/path/to/assets")`).

- Convert XeSS frame generation: see `tools/xefg/README.md`

## 4. Unified Upscaler Lifecycle

1. Compute input extent: `usvkUpscalerGetExactRenderExtent(scaler, quality, customScale, outputExtent, &renderExtent)`
2. Compute camera jitter: `usvkUpscalerGetJitterOffset(frameIdx, usvkUpscalerGetJitterPhaseCount(...), &jx, &jy)`
3. Create context: `usvkUpscalerCreate(&createInfo, &ctx)`
4. Record per-frame compute pass: `usvkUpscalerDispatch(ctx, &dispatchDesc)`
5. Retire finished GPU frames cleanly: `usvkUpscalerRetireFrame(ctx, completedFrameIndex)`
6. Tear down: `usvkUpscalerDestroy(ctx)`

## 5. Rust

See [rust/README.md](rust/README.md).
