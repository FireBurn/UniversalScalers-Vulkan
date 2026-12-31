# Integration guide

In the order you need them:

1. [Add it to your build](#1-add-it-to-your-build)
2. [Create the device](#2-create-the-device)
3. [The vendors' files](#3-the-vendors-files)
4. [Settings and a menu](#4-settings-and-a-menu)
5. [Upscale](#5-upscale)
6. [Generate frames](#6-generate-frames)
7. [Ship the game](#7-ship-the-game)
8. [Bring your own Vulkan loader](#8-bring-your-own-vulkan-loader)

Your game needs no code for any particular scaler. The library lists them, says what each needs from you, and says why one cannot run.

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
UsVkAssetsInfo info = { .application = "my-game", .ownFiles = &loader };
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
- After `usvkAssetsOpen`, every `usvkAssets…` function and the loader are safe from any thread, so one can poll while another reads. The game's own `ownFiles` callbacks have to be too. Only `usvkAssetsClose` needs the others to have finished.
- Until the files are there, another scaler stands in. Create the context again when a fetch has finished.
- While a fetch runs, pass NULL as the installed assets to the `usvkEvaluate…` functions behind your menu, so that it offers what is on its way.
- Tell players that DLSS 5's file comes from a copy that players keep, as NVIDIA does not offer it for download.
- Destroy the contexts before `usvkAssetsClose`.

### Only what the player picks

Every set together is a lot on mobile data. To get only what one scaler or frame generator needs:

```c
uint32_t missing = usvkAssetsGetMissing(assets, &caps) & usvkScalerGetAssetSets(scaler);   /* or usvkFrameGenGetAssetSets(backend) */
if (missing) {
    /* The card can run it and only its files are missing: offer "Download" instead of greying it out. */
    for (int set = 0; set < USVK_ASSET_SET_COUNT; ++set) {
        UsVkAssetSetInfo about;
        if ((missing >> set & 1u) && usvkAssetSetGetInfo((UsVkAssetSet)set, &about))
            show(about.label, about.downloadSize, about.licenceUrl);   /* no licence link for DLSS 5: see above */
    }
    if (playerAgrees)
        usvkAssetsFetchSets(assets, &caps, missing);
}
```

- XeSS and DLSS count as supported without their files, as a simpler version stands in. `missing` still has their bit.
- Sets asked for during a fetch come after it. `usvkAssetsPoll` reports the end once, after the last one, but each set can be used as soon as it is there.

### Android

- The app needs the `INTERNET` permission and Android 12. Nothing else has to be packaged.
- The files go to `no_backup/universal-scalers` in the app's private data, up to 420 MB. Set `UsVkAssetsInfo::dataDir` for another folder. Avoid `getFilesDir()`, as Android then stops backing up the app, and `getCacheDir()`, which it may empty.
- Uninstalling the app removes them. Apps cannot share a copy.

### Your own files

To handle the files yourself, use `usvkAssetLoaderInitDirectory(&loader, folder)` or fill in a `UsVkAssetLoader` with your own callbacks. The names are `fsr4_shaders/*`, `fsr4_mlfg_shaders/*`, `xess/xess-quality-1.xessvk`, `xefg_models/*`, `dlss4_models/{k,l,m}/*`, `dlssg_models/lite/*` and `dlss_models/*.bin`.

## 4. Settings and a menu

`UsVkSettings` holds the chosen scaler and the value of every option:

```c
UsVkSettings settings;
usvkSettingsInit(&settings, savedScalerKey);          /* "auto", "off", … */
for (uint32_t i = 0; i < usvkScalerOptionGetCount(); ++i)
    usvkSettingsSet(&settings, i, saved_text(usvkScalerOptionGetDescriptor(i)->key));
```

Saved text that makes no sense becomes something that does. `usvkSettingsGetText` gives the text to save.

To keep everything in one string instead, `usvkSettingsToString` writes `scaler=fsr4;quality=balanced;…` and `usvkSettingsFromString` reads it back. It only changes what the text names, so call `usvkSettingsInit` first.

For the menu:

- `usvkScalerGetMenuScaler(row)`: the scalers, from row 0 until it returns -1. `usvkScalerGetDescriptor` has their labels and descriptions.
- `usvkScalerGetMenuOption(id, row)`: the options of a scaler, from row 0 until it returns -1. `usvkScalerOptionGetDescriptor` says whether an option is a switch, a list or a range, and what is in it.
- `usvkSettingsShowOption(&settings, option)`: whether to show it now.
- `usvkCheckScalerSupport` for a scaler and `usvkEvaluateOption` for the choices of an option: what works on this card and with these files, to grey out the rest.
- `usvkDescribeScaler` and `usvkDescribeUnavailable`: a line of text for the player. They do not say which row to grey out.

```c
int id;
for (uint32_t row = 0; (id = usvkScalerGetMenuScaler(row)) >= 0; ++row) {
    const char *why = "";
    bool works = usvkCheckScalerSupport(&caps, &installed, id, &why);
    add_row(usvkScalerGetDescriptor(id)->label, works, why);        /* grey if it does not, with why as a tooltip */
}
for (uint32_t row = 0; (id = usvkScalerGetMenuOption(settings.scaler, row)) >= 0; ++row) {
    const UsVkOptionDescriptor *option = usvkScalerOptionGetDescriptor(id);
    UsVkChoiceAvailability state[USVK_MAX_OPTIONS];
    uint32_t count = usvkEvaluateOption(&caps, &installed, id, state, USVK_MAX_OPTIONS);
    if (!usvkSettingsShowOption(&settings, id))
        continue;
    for (uint32_t c = 0; c < count && c < USVK_MAX_OPTIONS; ++c)    /* none for a range */
        add_choice(option->label, option->choices[c].label, state[c].available, state[c].reason);
}
```

`usvkWriteReport` writes all of that as text, for a log or a bug report.

Use the counts from these functions, not the `_COUNT` values in the headers. A newer library may have more.

## 5. Upscale

`usvkScalerGetStage(settings.scaler)` says where in the frame the scaler goes:

| Stage | Where | Color you pass |
|---|---|---|
| `USVK_STAGE_BEFORE_TONE_MAPPING` | in place of your anti-aliasing, before bloom and tone mapping | linear, at render size |
| `USVK_STAGE_AFTER_TONE_MAPPING` | on the finished picture, before the interface. Your own anti-aliasing stays on | at output size. Color and output may be the same image |

Once, and again when the size changes or `usvkSettingsNeedNewUpscaler(&old, &settings)` says so:

1. For the first stage, `usvkUpscalerGetExactRenderExtent(settings.scaler, quality, customScale, outputExtent, &renderExtent)` gives the size to render at. The quality is `settings.values[USVK_OPTION_QUALITY]`.
2. `usvkUpscalerCreate(&createInfo, &context)`, with `createInfo.settings`. If it fails, `errorText` has the reason.
3. `usvkUpscalerGetStatus` says which scaler is really in use and why, and its `traits` say what to pass each frame: motion vectors, which depth, masks, and whether to jitter the camera.

Each frame:

1. With `USVK_TRAIT_JITTER`, `usvkUpscalerGetJitterOffset(frame, usvkUpscalerGetJitterPhaseCount(...), &x, &y)` gives the camera jitter to render with.
2. `usvkUpscalerDispatch(context, &desc)`, with `desc.settings`, records the work. Set `reset` after a camera cut. After tone mapping in HDR, `whiteLevel` is the color of SDR white. If it fails, `desc.errorText` (optional) has the reason.
3. `usvkUpscalerRetireFrame(context, frame)` once the GPU has finished that frame.

At the end, `usvkUpscalerDestroy(context)`.

## 6. Generate frames

`usvkSelectFrameGen(&caps, &installed, &settings, &backend, &why)` picks the method for `UsVkFrameGenCreateInfo::backend`. It does not have to match the upscaler.

1. `usvkFrameGenCreate(&createInfo, &context)`, with a swapchain of at least `usvkFrameGenRequiredImageCountMulti` images. If your color is linear, set `USVK_FRAMEGEN_FLAG_LINEAR_COLOR`.
2. Each frame, `usvkFrameGenPrepare` with depth, motion vectors and camera, then `usvkFrameGenDispatch` once per frame to generate. `interpolationPhase` is its place between the previous frame (0) and this one (1). Give it the picture without the interface, and draw the interface on each frame afterwards.
3. Present the generated frames, then the real one. After a reset show only the real frame: `usvkFrameGenShouldPresentGenerated` tells you.
4. `usvkFrameGenRetireFrame` once the GPU has finished, and `usvkFrameGenDestroy` at the end.

If a create call fails, `errorText` has the reason. `usvkFrameGenAcceptsFormat` says which color formats work: 8-bit RGBA and BGRA, also as sRGB, both 10-bit orders and RGBA16F. Its comment has the image usage they need. For a swapchain's format and color space, `usvkDescribeColor` gives the flags, the transfer function and the luminance to pass on. `frameSlots` has no use above `USVK_MAX_FRAME_SLOTS`.

### How many, and when

`usvkSettingsGetFrameGen` gives what the player chose, and `usvkFrameGenPace` turns that into the frames to show for each rendered one:

```c
UsVkFrameGenSettings chosen;
usvkSettingsGetFrameGen(&settings, displayHz, &chosen);

UsVkFrameGenPacingInfo info = { .now = usvkFrameGenGetTime(), .heldMilliseconds = held, .displayHz = displayHz,
    .multiplier = chosen.multiplier, .targetFps = chosen.targetFps, .minFps = chosen.minFps, .reset = reset };
UsVkFrameGenPacing pacing;
usvkFrameGenPace(&pacer, &info, &pacing);          /* pacer: a UsVkFrameGenPacer you keep, zeroed at first */
for (uint32_t i = 0; i < pacing.frameCount; ++i)
    if (pacing.frames[i].generated)
        dispatch(pacing.frames[i].phase);          /* and show each at its presentTime */
```

- Never more frames than the display has refreshes for. Pass a `displayHz` of 0 for no limit. The present mode makes no difference to that.
- With a multiplier, every rendered frame is shown. *Auto* generates as many between them as fit: 60 on a 60 Hz display from 30, and none from 40.
- With a target, rendered frames are topped up to that rate: 60 from 40. They are then not always shown themselves.
- `heldMilliseconds` is how long presenting held the game up. Without it, a game that is slowed down by too many frames looks like one that needs more.
- Call `usvkFrameGenPrepare` for every rendered frame, also when none is generated. The next one needs it.

### Presenting

`usvkFrameGenPresenterCreate` takes your swapchain, and `usvkFrameGenPresenterPresent` then acquires, copies, draws your interface through `recordOverlay`, submits, waits until each frame is due and presents it. Call it from a thread of its own, as it waits. It also returns how long it was held up, for `heldMilliseconds`: with such a thread, use the game's wait for it instead.

To do it yourself, `usvkFrameGenAcquireImages` and `usvkFrameGenBuildMultiPresentPlan` help.

### Only the finished picture

An emulator or a layer may have no depth, motion vectors or camera. Set `USVK_FRAMEGEN_FLAG_COLOR_ONLY`:

- `usvkFrameGenPrepare` needs only `commandBuffer`, `frameIndex`, `frameTimeMilliseconds`, `reset`, `transferFunction` and `color`. `usvkFrameGenDispatch` needs the same, with `output` and `interpolationPhase`.
- `color` can be another image each time, such as one of the swapchain. Take it out of `VK_IMAGE_LAYOUT_PRESENT_SRC_KHR` first.
- The library finds the motion in the pictures. That is never as good as real motion vectors, and the first frames after a reset are the worst. XeSS and FSR 4 do best at it, and FSR 3 is the fastest. `usvkSelectFrameGen` does not know about this, so for *Auto* you may want to try XeSS first.
- The interface is part of the picture, and moves with what is behind it.

## 7. Ship the game

- The licences of what the library converts with: `upstream/dxil-spirv/LICENSES.txt`, `upstream/glslang-16.7.0/LICENSE.txt` and `upstream/zstd-1.6.0/LICENSE`.
- The licences in [NOTICE.md](NOTICE.md).
- `dlssnr_shaders` from your build, for DLSS 5, beside your program or in the folder that `UsVkAssetsInfo::setupDir` names. With `USVK_DLSS_NR_SHADER_OUTPUT_DIR` set to that folder, the build puts them there.
- Not the converted files. They are the vendors'.

## 8. Bring your own Vulkan loader

For programs that open the loader or a driver themselves, build with `-DUSVK_NO_LOADER=ON`. The library then calls only the functions you give it, each context its own:

- `instance`, `getInstanceProcAddr` and `getDeviceProcAddr` in the create info of every upscaler and frame generator. Without `getDeviceProcAddr`, the device's functions come from the instance's `vkGetDeviceProcAddr`.
- `usvkQueryDeviceCapabilitiesVia` and `usvkQueryRequiredDeviceFeaturesVia` in place of the calls without `Via`, which return false in such a build.

If your project has a `Vulkan::Headers` target, add it before this library. Otherwise CMake looks for the headers, and on Android finds the older ones of the NDK.

These also work without the option, and the system loader then has whatever you leave out.
