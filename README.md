# UniversalScalers-Vulkan

Upscaling, frame generation and DLSS 5 for Vulkan games, on any vendor's graphics card, behind one C interface.

1. [What is in it](#what-is-in-it)
2. [Quick start](#quick-start)
3. [Getting the vendors' files](#getting-the-vendors-files)
4. [Which cards run what](#which-cards-run-what)
5. [Replacing the library inside a game](#replacing-the-library-inside-a-game)
6. [Reference](#reference)

More: [integration guide](INTEGRATION_GUIDE.md) for adding it to a game, [Rust crates](rust/README.md), [where each part comes from](UPSTREAM.md), [licences](NOTICE.md).

## What is in it

"Built in" works straight away. "Fetched" needs the vendor's own files, which we may not ship: the library [downloads and converts them](#getting-the-vendors-files).

### Upscalers

| Key | Upscaler | Files | Notes |
| --- | --- | --- | --- |
| `auto` | Automatic | | The best one for the card and the files present |
| `fsr1` | AMD FSR 1 | Built in | Spatial |
| `fsr3` | AMD FSR 3.1.6 | Built in | Temporal |
| `fsr4` | AMD FSR 4.1.2 | Fetched | Temporal, neural. One model each for RDNA 2, RDNA 3 and RDNA 4, and a light one |
| `xess` | Intel XeSS 2.0.2 | Fetched | Temporal, neural. The newest there is: SDK 3.0.2 still has 2.0.2. Without its files, a simple spatial scaler stands in |
| `dlss` | NVIDIA DLSS 4 (model K) and 4.5 (models L and M) | Fetched | Temporal, neural. M looks best for its cost and L is the slowest. Without its files, FSR 4, XeSS or FSR 3 stands in |
| `nis` | NVIDIA Image Scaling 1.0.3 | Built in | Spatial, one pass |
| `asr` | Arm ASR 25.06 | Built in | Temporal, based on FSR 2 |
| `sgsr1` | Qualcomm SGSR 1 | Built in | Spatial, one pass |
| `sgsr2` | Qualcomm SGSR 2 | Built in | Temporal, light |

Temporal scalers need depth, motion vectors and camera jitter. Spatial ones need only the picture.

### Frame generation

Each makes 1 to 5 frames per rendered one, and works with every upscaler.

| Backend | Files | Needs |
| --- | --- | --- |
| FSR 3.1.6 | Built in | Any card |
| FSR 4 ML | Fetched | Matrices of 8-bit floats (RDNA 4) |
| DLSS | Fetched | Any card with FP16 and 16-bit storage |
| XeSS 1.3 | Fetched | Any card with INT8 dot products |

They want depth, motion vectors and the camera, but can also work from the finished picture alone, for emulators and layers. The library also has the settings, the pacing (a multiplier, as many as fit, or topping up to the display's rate) and the presenting.

### DLSS 5

DLSS 5 neural rendering redraws the finished picture with NVIDIA's network. Its files are fetched like the others. It has a full network for every supported card and a smaller, lighter one for RDNA 4 only.

## Quick start

You need CMake, a C11 and C++20 compiler, the Vulkan headers and loader, and `glslang`.

```bash
cmake -S . -B build
cmake --build build --parallel "$(nproc)"
ctest --test-dir build --output-on-failure
build/usvk_capability_probe        # what your card can run
build/usvk-setup fetch             # the vendors' files, about 410 MB
```

In your own CMake project:

```cmake
add_subdirectory(extern/UniversalScalers-Vulkan EXCLUDE_FROM_ALL)
target_link_libraries(my_game PRIVATE UniversalScalers::Vulkan)
```

A game needs no code for any particular scaler: it asks the library for the list, passes the player's settings back, and a newer library brings new scalers to the same menu.

Then follow the [integration guide](INTEGRATION_GUIDE.md). [`examples/minimal_upscaler`](examples/minimal_upscaler) is the smallest program that uses it.

## Getting the vendors' files

FSR 4, XeSS, DLSS, DLSS 5 and the frame generators run the vendors' own networks. The library downloads the DLLs, checks them and converts the parts it needs, on a thread of its own while the game runs. That takes about a minute on a fast connection. See [the guide](INTEGRATION_GUIDE.md#3-the-vendors-files) for how a game asks for it.

The program `usvk-setup` does the same by hand:

```text
usvk-setup                        show what is there and which games use it
usvk-setup fetch [SET...]         download and convert: fsr4 fsr4_mlfg xess xefg dlss dlssg dlss5
usvk-setup import FILE...         convert a DLL that you already have
usvk-setup clean                  remove what no game needs
usvk-setup install-library FILE   use this build of the library in every game that has an older one
usvk-setup remove-library         let games use their own again
```

- **Where they come from:** the vendors' own GitHub repositories, except for DLSS 5. NVIDIA does not offer `nvngx_dlssnr.dll` for download, so it comes from a [copy that players keep](https://github.com/RankFTW/rhi-repo/releases/tag/dlssnr-310.9.16-nvidia). It is only used if its checksum is that of the file NVIDIA signed.
- **It needs nothing that a game would have to ship.** The download uses WinHTTP on Windows, Java's own classes on Android, and libcurl or the `curl` program elsewhere.
- **Do not pass the results on.** They hold the vendors' code and data.

### One folder for every game

The files are in `~/.local/share/universal-scalers`, or `%LOCALAPPDATA%\UniversalScalers` on Windows, or the folder in `USVK_DATA_DIR`. Every game uses the same copy. Android does not let apps share, so each has its own there, in `no_backup/universal-scalers` of its private data, which goes when the app is uninstalled.

Each set has a version, so games with different versions of this library can share the folder. A fetch also removes:

- versions that a newer one replaces and nothing has open
- versions no game has used for 90 days
- what interrupted downloads left

## Which cards run what

Tested on RDNA 4, RDNA 3, Vega (Renoir), an Adreno 840 (DLSS 4, 4.5 and 5 only) and, by a user, on an RTX 5090 with Windows 11. Intel, RDNA 1 and RDNA 2 are untested on real cards. Known problems on the RTX 5090: DLSS 4.5 (models L and M) gives a damaged picture, so use DLSS 4 (model K) there, and FSR 4's `412_lite_i8` and `412_i8_2` look worse than they do on AMD cards. When a card cannot run something, its availability check says why in `reason`.

- **Built in:** any Vulkan 1.2 card.
- **DLSS 4, 4.5 and DLSS frame generation:** any Vulkan 1.2 card with FP16 and 16-bit storage. They use NVIDIA's networks but none of its hardware features. DLSS 4 and 4.5 use `VK_KHR_cooperative_matrix` where the card has FP16 matrices of 16x16x16 (AMD) or 64x16x16 (Adreno 840 and 850); the library asks the driver which. On an Adreno they need those matrices and Mesa's Turnip driver: an Adreno 840 takes 16 ms for DLSS 4, 39 ms for 4.5 M and 54 ms for 4.5 L from 640x360 to 1280x720. Qualcomm's own driver takes minutes to compile the shaders, so they are off there.
- **DLSS 5** has four versions of its shaders:

| Tier | Cards |
| --- | --- |
| `coopmat_fp8` | RDNA 4 |
| `coopmat_fp16` | RDNA 3 |
| `coopmat_rows64` | Adreno 840 and 850 with Mesa's Turnip driver and its `VK_KHR_cooperative_matrix`. Tested on the 840, where it is too slow for play: 160 ms a frame for a 640x360 picture and 240 ms for 1280x720. Its network never exceeds 1280x720, as Android resets the GPU after two seconds |
| `wave32_sw` | Any other card with FP16, 32- or 64-lane subgroups and 32 KB of compute shared memory. NVIDIA and Intel use this one, as the first two are built round 16x16x16 matrices in AMD's layout |

## Replacing the library inside a game

A game contains this library, but a newer build can take over without touching the game, as SDL allows:

```bash
build/usvk-setup install-library build/libuniversal_scalers.so
```

From its next start, every game with an older version uses that one.

- `USVK_LIBRARY=/path/to/libuniversal_scalers.so` picks one for a single run, and `USVK_LIBRARY=builtin` the game's own.
- `usvkGetLibraryDescription()` says which one is in use.
- It works for games built with version 2.1 or later, as long as `USVK_ABI_VERSION` is the same.

If you work on the library, read the comment on `USVK_ABI_VERSION` in [`usvk_catalog.h`](include/usvk_catalog.h) before changing a public structure or function. Two tests, `usvk_setup_test` and `usvk_public_functions_listed`, fail if a change would break older games.

## Reference

### CMake targets

| Target | Contents |
| --- | --- |
| `UniversalScalers::Vulkan` | Everything |
| `UniversalScalers::Catalog` | Names, options and presets for a menu. Does not need Vulkan |

### Headers

| Header | Contents |
| --- | --- |
| [`usvk.h`](include/usvk.h) | Includes all the others |
| [`usvk_catalog.h`](include/usvk_catalog.h) | The scalers, their options, and the player's settings |
| [`usvk_types.h`](include/usvk_types.h) | Results, images, buffers, asset loaders, depth and camera-cut helpers |
| [`usvk_capabilities.h`](include/usvk_capabilities.h) | What the card and the files allow, and the Vulkan features to enable |
| [`usvk_setup.h`](include/usvk_setup.h) | The shared folder and background downloads |
| [`usvk_upscaler.h`](include/usvk_upscaler.h) | Every scaler, DLSS 5 included |
| [`usvk_framegen.h`](include/usvk_framegen.h) | Frame generation, and helpers to present the frames |
| [`usvk_neural_render.h`](include/usvk_neural_render.h) | DLSS 5 internals. `usvk_upscaler.h` is easier |
| [`usvk_fsr4.h`](include/usvk_fsr4.h) | FSR 4 internals. `usvk_upscaler.h` is easier |

### CMake options

| Option | Default | Effect |
| --- | --- | --- |
| `USVK_BUILD_SETUP` | On | Lets the library download and convert the vendors' files, and builds `usvk-setup`. Adds about 5 MB |
| `USVK_BUILD_DLSS_NR` | On | Builds DLSS 5. Its shaders take a few minutes |
| `USVK_BUILD_SHARED` | On when built by itself | Builds the library that can replace a game's own |
| `USVK_NO_LOADER` | Off | Needs only the Vulkan headers and refers to no Vulkan function. See [Bring your own Vulkan loader](INTEGRATION_GUIDE.md#8-bring-your-own-vulkan-loader). Turns `USVK_BUILD_SHARED` off |
| `USVK_BUILD_TESTS`, `USVK_BUILD_PROBE` | On | Tests and `usvk_capability_probe` |
| `USVK_BUILD_EXAMPLES`, `USVK_INSTALL` | Off | Examples and install rules |
| `USVK_DLSS_NR_SHADER_OUTPUT_DIR` | `dlssnr_shaders` in the build folder | Where the DLSS 5 shaders go |
| `USVK_GLSLANG` | `glslangValidator` | The compiler for the DLSS 5 shaders |

### Measuring picture quality

These run on a real card. `ASSETS` is a folder with the converted files, and `USVK_VALIDATE=1` turns Vulkan validation on.

```bash
build/usvk_upscale_quality xess ASSETS --device NAME --render 640x360 --output 1280x720
build/usvk_framegen_quality dlss ASSETS --device NAME --generated 3
```

If DLSS 4.5 or FSR 4 looks wrong on one card, save what each stage wrote on that card and on a good one, and compare. The first stage with a large error is where it goes wrong:

```bash
build/usvk_upscale_quality dlss ASSETS --backend dlss45_m --device NAME --render 160x90 --output 320x180 --frames 3 --stages one.bin
build/usvk_upscale_quality compare one.bin other.bin
```

### Folders

| Folder | Contents |
| --- | --- |
| `include` | Public headers |
| `src` | The library. `src/shaders` holds its compiled shaders, so building needs no shader compiler apart from DLSS 5's |
| `shaders` | The shaders' sources |
| `upstream` | Other projects' code |
| `src/setup` | Downloading and converting the vendors' files |
| `tools` | Scripts that recompile `src/shaders`, for maintainers only |
| `rust`, `examples`, `tests` | |
