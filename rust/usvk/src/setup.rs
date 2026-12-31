use crate::assets::Shared;
use crate::{AssetLoader, Error, GpuCapabilities, Result};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use usvk_sys as sys;

/// The models and shaders that games share.
///
/// [`fetch`](Self::fetch) downloads the vendors' files and converts them in the
/// background.
pub struct SharedAssets {
    owner: Rc<Shared>,
}

/// What [`SharedAssets::poll`] found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FetchEvent {
    /// A line to show the player.
    Progress(String),
    /// It ended, with or without success. There may be new files: ask
    /// [`AssetLoader::installed`] again.
    Finished { complete: bool },
}

impl SharedAssets {
    /// `application` is a short name, for the list of who uses what.
    /// `setup_dir` holds `dlssnr_shaders`, for DLSS 5; by default that is the program's folder.
    pub fn open(application: &str, setup_dir: Option<&Path>) -> Result<Self> {
        let application = CString::new(application).map_err(|_| Error::InvalidArgument)?;
        let setup_dir = setup_dir
            .map(|dir| {
                CString::new(dir.to_str().ok_or(Error::InvalidArgument)?)
                    .map_err(|_| Error::InvalidArgument)
            })
            .transpose()?;
        let info = sys::UsVkAssetsInfo {
            application: application.as_ptr(),
            setupDir: setup_dir
                .as_ref()
                .map_or(std::ptr::null(), |dir| dir.as_ptr()),
            ..Default::default()
        };
        let mut raw = std::ptr::null_mut();
        // SAFETY: the pointers are valid for the call, and what they point to is copied.
        Error::check(unsafe { sys::usvkAssetsOpen(&info, &mut raw) })?;
        Ok(Self {
            owner: Rc::new(Shared(raw)),
        })
    }

    pub fn loader(&self) -> AssetLoader {
        AssetLoader::shared(self.owner.clone())
    }

    /// The folder of a set, such as `dlss_models` for DLSS 5.
    pub fn folder(&self, name: &str) -> Option<PathBuf> {
        let name = CString::new(name).ok()?;
        // SAFETY: the handle is alive, and the text is copied before it can change.
        let path = unsafe { sys::usvkAssetsGetFolder(self.owner.0, name.as_ptr()) };
        if path.is_null() {
            return None;
        }
        Some(unsafe { CStr::from_ptr(path) }.to_str().ok()?.into())
    }

    /// Whether anything is missing that this GPU can use and that can be downloaded.
    pub fn needs_fetch(&self, gpu: &GpuCapabilities) -> bool {
        // SAFETY: both pointers are valid for the call.
        unsafe { sys::usvkAssetsNeedFetch(self.owner.0, &gpu.raw) }
    }

    /// Starts getting that: up to 410 MB. Ask the player or tell them.
    pub fn fetch(&mut self, gpu: &GpuCapabilities) -> Result<()> {
        // SAFETY: both pointers are valid for the call.
        Error::check(unsafe { sys::usvkAssetsFetch(self.owner.0, &gpu.raw) })
    }

    /// The sets that are missing and that this GPU can use, as bits:
    /// `1 << UsVkAssetSet::USVK_ASSET_SET_DLSS.0`.
    pub fn missing(&self, gpu: &GpuCapabilities) -> u32 {
        // SAFETY: both pointers are valid for the call.
        unsafe { sys::usvkAssetsGetMissing(self.owner.0, &gpu.raw) }
    }

    /// Like [`fetch`](Self::fetch), but only those of `sets` that are missing.
    pub fn fetch_sets(&mut self, gpu: &GpuCapabilities, sets: u32) -> Result<()> {
        // SAFETY: both pointers are valid for the call.
        Error::check(unsafe { sys::usvkAssetsFetchSets(self.owner.0, &gpu.raw, sets) })
    }

    /// Never waits. Call it, each frame for example, until it returns `None`.
    pub fn poll(&mut self) -> Option<FetchEvent> {
        let mut line = [0; 512];
        // SAFETY: the handle is alive and the size is that of the buffer.
        let state =
            unsafe { sys::usvkAssetsPoll(self.owner.0, line.as_mut_ptr(), line.len() as u32) };
        match state {
            sys::UsVkFetchState::USVK_FETCH_DONE => Some(FetchEvent::Finished { complete: true }),
            sys::UsVkFetchState::USVK_FETCH_FAILED => {
                Some(FetchEvent::Finished { complete: false })
            }
            _ => Some(crate::field_text(&line))
                .filter(|line| !line.is_empty())
                .map(FetchEvent::Progress),
        }
    }
}
