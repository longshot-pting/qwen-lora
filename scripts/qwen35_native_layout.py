"""Native-video canvas sizes, pinned in content-addressed clip descriptors."""


def frame_size(clip):
    # Missing metadata means the original v5-video 512-square contract.
    size = clip.get('frame_size', [512, 512])
    if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int for n in size):
        raise ValueError('frame_size must be [width, height] integers')
    if size not in ([512, 512], [512, 448]):
        raise ValueError(f'Unsupported native-video frame_size: {size}')
    return tuple(size)
