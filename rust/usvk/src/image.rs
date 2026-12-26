use crate::{Error, Result};
use ash::vk;
use usvk_sys as sys;

/// An image handed to an upscaler.
#[derive(Clone, Copy, Debug)]
pub struct Image {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    /// The layout it is in when the recorded work starts: `GENERAL`,
    /// `SHADER_READ_ONLY_OPTIMAL`, a transfer layout or `PRESENT_SRC_KHR`.
    pub layout: vk::ImageLayout,
}

impl Image {
    pub(crate) fn to_raw(self) -> Result<sys::UsVkImage> {
        // SAFETY: both are conversions that take any value.
        let (format, layout) = unsafe {
            (
                sys::usvkVkFormatToSurfaceFormat(self.format),
                sys::usvkVkLayoutToImageLayout(self.layout),
            )
        };
        // The library reads a layout it does not know as undefined, which
        // would discard the contents.
        if layout == sys::UsVkImageLayout::USVK_IMAGE_LAYOUT_UNDEFINED {
            return Err(Error::InvalidArgument);
        }
        Ok(sys::UsVkImage {
            image: self.image,
            view: self.view,
            vkFormat: self.format,
            format,
            extent: raw_extent(self.extent),
            mipLevels: 1,
            layout,
        })
    }

    pub(crate) fn optional(image: Option<Self>) -> Result<sys::UsVkImage> {
        image.map_or_else(|| Ok(sys::UsVkImage::default()), Self::to_raw)
    }
}

pub(crate) fn raw_extent(extent: vk::Extent2D) -> sys::UsVkExtent2D {
    sys::UsVkExtent2D {
        width: extent.width,
        height: extent.height,
    }
}
