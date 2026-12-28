# Converting Intel's XeSS Frame Generation

`usvk-setup fetch xefg` downloads the DLL from Intel's repository and converts it. `usvk-setup import libxess_fg.dll` does
so with your own copy.

It reads everything straight from the DLL of XeSS SDK 3.0.2 and gives the same files, byte for byte, as the capture
described below. Use the capture for other versions, and to compare the port with Intel's own output.

## Capturing

Makes the `xefg_models` folder from your own copy of `libxess_fg.dll`. Intel's library runs once under Wine while
`capture.exe` records its shaders and weights, so any GPU with Vulkan and vkd3d-proton will do. The results contain
Intel's code and data: keep them to yourself.

You need MinGW, Wine with vkd3d-proton (`d3d12`, `d3d12core`) and DXVK's `dxgi`, `spirv-as`, `spirv-dis` and `spirv-val`,
[dxil-spirv](https://github.com/HansKristian-Work/dxil-spirv), and the
[XeSS SDK](https://github.com/intel/xess) (3.0.2 was used).

1. Build. In SDK 3.0.2 `inc/xell/xell.h` does not compile as C: near its end, change `sizeof(_xell_latency_marker_type_t)` to `sizeof(xell_latency_marker_type_t)`.

   ```sh
   x86_64-w64-mingw32-gcc -O1 -w -I SDK/inc tools/xefg/capture.c -o SDK/bin/capture.exe -ld3d12 -ldxgi -ldxguid -luser32 -luuid
   ```

2. Save test frames, then capture four kinds of input. Use Wine paths, such as `Z:/tmp/frames`.

   ```sh
   usvk_framegen_quality fsr3 ASSETS --size 1280x720 --render 640x360 --save frames
   usvk_framegen_quality fsr3 ASSETS --size 1280x720 --render 1280x720 --save full
   cd SDK/bin
   wine capture.exe frames main 1280 720 640 360 6 4
   NOSAVE=1 FLAGS=1 wine capture.exe frames inverted 1280 720 640 360 6 4
   NOSAVE=1 wine capture.exe full full 1280 720 1280 720 6 4
   NOSAVE=1 FLAGS=1 wine capture.exe full full_inverted 1280 720 1280 720 6 4
   ```

   The output folders must exist. Each frame should report `frames 2`.

3. Pack: `python3 tools/xefg/pack_xefg.py DXIL_SPIRV xefg_models main inverted full full_inverted`

4. Check: `USVK_VALIDATE=1 usvk_framegen_quality xess ASSETS` should score about 27.4 dB without validation errors.

## Notes

- SDK 3.0.2 gives 33 shaders and 3,467,008 bytes of weights. The weights do not depend on the resolution. If a new
  version prints other sizes, compare `trace.txt` with the table in `src/usvk_xefg.cpp`.
- `main` also holds every buffer after each pass, to compare the port with. At 1280x720, 1366x768 and 1920x1080 the port
  gives exactly Intel's pixels.
- Intel's library makes one frame per real one on other vendors' cards. Its shaders take the moment as a constant, so
  the port makes up to five. Motion is estimated for the midpoint, and `shaders/xefg/retime.comp` rescales it.
- `coarse_down1` writes signed values and reads them as unsigned, which needs a mutable image format in Vulkan.
- GPU-assisted validation reports a shared memory race in `blend_up4`. It is in Intel's shader: four threads write the
  same value.
