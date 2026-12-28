# Integration guide

In the order you need them:

1. [Add it to your build](#1-add-it-to-your-build)
2. [Create the device](#2-create-the-device)
3. [The vendors' files](#3-the-vendors-files)
4. [Upscale](#4-upscale)
5. [Generate frames](#5-generate-frames)
6. [DLSS 5](#6-dlss-5)
7. [Ship the game](#7-ship-the-game)

Two rules hold throughout:

- **Set every structure to zero before filling it in**: `= {0}`, `memset` or designated initialisers. Later versions use the `reserved` space, and zero means the old behaviour. That is what lets a [newer library](README.md#replacing-the-library-inside-a-game) run your game.
- **Wait for the GPU before destroying anything.**

For Rust, see [rust/README.md](rust/README.md).

## 1. Add it to your build

```cmake
add_subdirectory(extern/UniversalScalers-Vulkan EXCLUDE_FROM_ALL)
target_link_libraries(my_renderer PRIVATE UniversalScalers::Vulkan)
# For a menu that does not use Vulkan:
target_link_libraries(my_ui PRIVATE UniversalScalers::Catalog)
```

## 2. Create the device

Ask which extensions and features the scalers can use on this card:

```c
UsVkRequiredDeviceFeatures req;
usvkQueryRequiredDeviceFeatures(physicalDevice, &req);
```

Chain the supported structures into `VkDeviceCreateInfo::pNext`: `req.vk11`, `req.vk12` and `req.vk13`, and the optional `computeDerivatives`, `cooperativeMatrix`, `shaderFloat8` and `cooperativeMatrix2`. Pass `req.extensionNames` and `req.extensionCount` too.

After `vkCreateDevice`, work out what is really enabled:

```c
UsVkGpuCapabilities hwCaps, caps;
usvkQueryDeviceCapabilities(physicalDevice, &hwCaps);
usvkIntersectEnabledCapabilities(&hwCaps, &deviceCreateInfo, &caps);
```

## 3. The vendors' files

Skip this if the built-in scalers are enough.

FSR 4, XeSS, DLSS and their frame generators read files that you may not ship. The library can download and convert them while the game runs, into a folder that every game shares:

```c
UsVkAssetsInfo info = { .application = "my-game", .setupDir = "/path/to/that/folder", .ownFiles = &loader };
UsVkAssets *assets;
usvkAssetsOpen(&info, &assets);
usvkProbeInstalledAssets(usvkAssetsGetLoader(assets), &installed);
if (usvkAssetsNeedFetch(assets, &caps))
    usvkAssetsFetch(assets, &caps);   /* up to 410 MB: ask the player or tell them */

/* Each frame. It never waits. */
char line[256];
UsVkFetchState state;
while ((state = usvkAssetsPoll(assets, line, sizeof(line))) == USVK_FETCH_RUNNING && line[0])
    show(line);
if (state == USVK_FETCH_DONE || state == USVK_FETCH_FAILED)
    usvkProbeInstalledAssets(usvkAssetsGetLoader(assets), &installed);   /* some of it may be new */
```

- `usvkAssetsGetLoader(assets)` is the loader for every `assetLoader` below.
- Until the files are there, another scaler stands in. Create the context again when a fetch has finished.
- While a fetch runs, pass NULL as the installed assets to the `usvkEvaluate…` functions behind your menu, so that it offers what is on its way.
- Tell players that DLSS 5's file comes from a copy that players keep, as NVIDIA does not offer it for download.
- Destroy the contexts before `usvkAssetsClose`.

To handle the files yourself, use `usvkAssetLoaderInitDirectory(&loader, folder)` or fill in a `UsVkAssetLoader` with your own callbacks. The names are `fsr4_shaders/*`, `fsr4_mlfg_shaders/*`, `xess/xess-quality-1.xessvk`, `xefg_models/*`, `dlss4_models/{k,l,m}/*`, `dlssg_models/lite/*` and `dlss_models/*.bin`.

## 4. Upscale

Once, and again when the size, scaler or quality changes:

1. `usvkUpscalerGetExactRenderExtent(scaler, quality, customScale, outputExtent, &renderExtent)` gives the size to render at.
2. `usvkUpscalerCreate(&createInfo, &context)`. `usvkUpscalerGetStatus` says which scaler is really in use and why.

Each frame:

1. `usvkUpscalerGetJitterOffset(frame, usvkUpscalerGetJitterPhaseCount(...), &x, &y)` gives the camera jitter to render with.
2. `usvkUpscalerDispatch(context, &desc)` records the work. Do this before bloom, tone mapping and the interface. Set `reset` after a camera cut.
3. `usvkUpscalerRetireFrame(context, frame)` once the GPU has finished that frame.

At the end, `usvkUpscalerDestroy(context)`.

## 5. Generate frames

`UsVkFrameGenCreateInfo::backend` picks the method. It does not have to match the upscaler.

1. `usvkFrameGenCreate(&createInfo, &context)`, with a swapchain of at least `usvkFrameGenRequiredImageCountMulti` images.
2. Each frame, `usvkFrameGenPrepare` with depth, motion vectors and camera, then `usvkFrameGenDispatch` once per frame to generate. `interpolationPhase` is its place between the previous frame (0) and this one (1). Give it the picture without the interface, and draw the interface on each frame afterwards.
3. Present the generated frames, then the real one. `usvkFrameGenAcquireImages` and `usvkFrameGenBuildMultiPresentPlan` help. After a reset show only the real frame: `usvkFrameGenShouldPresentGenerated` tells you.
4. `usvkFrameGenRetireFrame` once the GPU has finished, and `usvkFrameGenDestroy` at the end.

## 6. DLSS 5

It runs on the finished picture, after upscaling.

1. `usvkNrQueryCapabilities` says whether the card can.
2. `usvkNrCreate`, with `modelDir` from `usvkAssetsGetFolder(assets, "dlss_models")` and `shaderDir` set to the `dlssnr_shaders` folder of your build.
3. `usvkNrDispatch` each frame, and `usvkNrDestroy` at the end.

## 7. Ship the game

- `usvk-setup` and `glslang` in one folder, the `setupDir` of step 3. Their CMake targets are `usvk_setup` and your own glslang's.
- Their licences: `upstream/dxil-spirv/LICENSES.txt`, `upstream/zstd-1.6.0/LICENSE` and glslang's `LICENSE.txt`.
- The licences in [NOTICE.md](NOTICE.md).
- `dlssnr_shaders`, if you use DLSS 5.
- Not the converted files. They are the vendors'.
