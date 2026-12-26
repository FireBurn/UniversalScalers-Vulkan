use usvk_sys::UsVkResult;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    InvalidArgument,
    OutOfMemory,
    NotFound,
    Unsupported,
    Vulkan,
    Io,
    Internal,
    NotInitialized,
    MissingAssets,
    IncompatibleDevice,
    /// A code this version of the crate does not know.
    Unknown(i32),
    /// The library explained the failure in words.
    Message(String),
}

impl Error {
    pub(crate) fn check(result: UsVkResult) -> Result<()> {
        Err(match result {
            UsVkResult::USVK_OK => return Ok(()),
            UsVkResult::USVK_ERROR_INVALID_ARGUMENT => Self::InvalidArgument,
            UsVkResult::USVK_ERROR_OUT_OF_MEMORY => Self::OutOfMemory,
            UsVkResult::USVK_ERROR_NOT_FOUND => Self::NotFound,
            UsVkResult::USVK_ERROR_UNSUPPORTED => Self::Unsupported,
            UsVkResult::USVK_ERROR_VULKAN => Self::Vulkan,
            UsVkResult::USVK_ERROR_IO => Self::Io,
            UsVkResult::USVK_ERROR_INTERNAL => Self::Internal,
            UsVkResult::USVK_ERROR_NOT_INITIALIZED => Self::NotInitialized,
            UsVkResult::USVK_ERROR_MISSING_ASSETS => Self::MissingAssets,
            UsVkResult::USVK_ERROR_INCOMPATIBLE_DEVICE => Self::IncompatibleDevice,
            UsVkResult(code) => Self::Unknown(code),
        })
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidArgument => "invalid argument",
            Self::OutOfMemory => "out of memory",
            Self::NotFound => "not found",
            Self::Unsupported => "not supported",
            Self::Vulkan => "a Vulkan call failed",
            Self::Io => "could not read a file",
            Self::Internal => "internal error",
            Self::NotInitialized => "not initialised",
            Self::MissingAssets => "model or shader files are missing",
            Self::IncompatibleDevice => "the GPU cannot run this",
            Self::Unknown(code) => return write!(f, "unknown error {code}"),
            Self::Message(message) => message,
        })
    }
}

impl std::error::Error for Error {}
