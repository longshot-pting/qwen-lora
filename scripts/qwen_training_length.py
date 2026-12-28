"""Count the real ms-swift training token stream on CPU, without model weights.

Pixel values are unnecessary for token length. Supply the exact resized image
grids to the original template, preserving image tags, wrappers and SFT targets.
"""
import copy
from pathlib import Path
from unittest.mock import patch


class TrainingTokenCounter:
    def __init__(self, model, image_max_token_num):
        from swift.model import get_processor
        from swift.template import get_template
        self.processor = get_processor(str(model), download_model=False)
        self.image_max_token_num = image_max_token_num
        self.image_processor = self.processor.image_processor
        self.template = get_template(self.processor, template_type='qwen3_5',
            enable_thinking=False, add_non_thinking_prefix=True,
            loss_scale='ignore_empty_think')
        self.template.set_mode('train')
        self.template.load_images = False
        self.shapes = {}

    def grid(self, path):
        from PIL import Image
        from qwen_vl_utils.vision_process import smart_resize, IMAGE_MIN_TOKEN_NUM
        if path not in self.shapes:
            factor = self.image_processor.patch_size * self.image_processor.merge_size
            with Image.open(path) as image:
                width, height = image.size
            height, width = smart_resize(height, width, factor=factor,
                min_pixels=IMAGE_MIN_TOKEN_NUM*factor**2,
                max_pixels=self.image_max_token_num*factor**2)
            self.shapes[path] = [1, height//self.image_processor.patch_size,
                                width//self.image_processor.patch_size]
        return self.shapes[path]

    def count(self, sample):
        import torch
        owner = self

        class GridProcessor:
            patch_size = owner.image_processor.patch_size
            merge_size = owner.image_processor.merge_size

            def __call__(self, images, **kwargs):
                return {'image_grid_thw':torch.tensor([owner.grid(path) for path in images])}

        with patch.object(self.processor,'image_processor',GridProcessor()), \
             patch('qwen_vl_utils.fetch_image',lambda item,**kwargs:item['image']):
            encoded = self.template.encode(copy.deepcopy(sample))
        return len(encoded['input_ids'])
