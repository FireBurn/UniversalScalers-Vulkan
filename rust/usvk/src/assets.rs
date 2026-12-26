use crate::{Error, Result};
use std::ffi::CString;
use std::path::Path;
use usvk_sys as sys;

/// Finds extracted models and shaders under a directory.
///
/// The library ships without them: see `INTEGRATION_GUIDE.md` for extracting
/// them from files you supply.
#[derive(Clone)]
pub struct AssetLoader {
    // Boxed because contexts keep a pointer to it until they are destroyed.
    raw: Box<sys::UsVkAssetLoader>,
}

impl AssetLoader {
    pub fn directory(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_str().ok_or(Error::InvalidArgument)?;
        let mut raw = Box::<sys::UsVkAssetLoader>::default();
        // The library would cut a longer path short.
        if root.len() >= raw.rootDir.len() {
            return Err(Error::InvalidArgument);
        }
        let root = CString::new(root).map_err(|_| Error::InvalidArgument)?;
        // SAFETY: both pointers are valid for the call, and the text is copied.
        unsafe { sys::usvkAssetLoaderInitDirectory(&mut *raw, root.as_ptr()) };
        Ok(Self { raw })
    }

    pub fn contains(&self, relative_path: &str) -> bool {
        CString::new(relative_path).is_ok_and(|path| {
            // SAFETY: the loader and the path are valid for the call.
            unsafe { sys::usvkAssetLoaderFileExists(&*self.raw, path.as_ptr()) }
        })
    }

    pub fn installed(&self) -> InstalledAssets {
        let mut raw = sys::UsVkInstalledAssets::default();
        // SAFETY: both pointers are valid for the call.
        unsafe { sys::usvkProbeInstalledAssets(&*self.raw, &mut raw) };
        InstalledAssets { raw }
    }

    pub(crate) fn as_ptr(&self) -> *const sys::UsVkAssetLoader {
        &*self.raw
    }
}

/// Which optional models and shaders were found.
#[derive(Clone, Copy, Debug, Default)]
pub struct InstalledAssets {
    pub raw: sys::UsVkInstalledAssets,
}
