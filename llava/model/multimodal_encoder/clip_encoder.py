import torch
import torch.nn as nn
import json
import os

from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig
from safetensors import safe_open

# config "mm_vision_select_feature": "patch"
class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        self.is_loaded = False

        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')

        if not delay_load:
            self.load_model()
        else:
            if self._is_llava_root_checkpoint():
                self.cfg_only = CLIPVisionConfig(**self._read_llava_vision_config())
            else:
                self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)

    def _config_path(self):
        return os.path.join(self.vision_tower_name, 'config.json')

    def _is_llava_root_checkpoint(self):
        config_path = self._config_path()
        if not os.path.exists(config_path):
            return False
        with open(config_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get('model_type') == 'llava' and 'vision_config' in data

    def _read_llava_vision_config(self):
        with open(self._config_path(), 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data['vision_config']

    def _load_llava_root_vision_weights(self):
        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel(CLIPVisionConfig(**self._read_llava_vision_config()))
        state_dict = {}
        index_path = os.path.join(self.vision_tower_name, 'model.safetensors.index.json')
        if os.path.exists(index_path):
            with open(index_path, 'r', encoding='utf-8') as f:
                index_data = json.load(f)
            shard_files = sorted(set(v for k, v in index_data['weight_map'].items() if k.startswith('vision_tower.')))
        else:
            shard_files = sorted([name for name in os.listdir(self.vision_tower_name) if name.endswith('.safetensors')])
        for shard_file in shard_files:
            shard_path = os.path.join(self.vision_tower_name, shard_file)
            with safe_open(shard_path, framework='pt') as f:
                for key in f.keys():
                    if key.startswith('vision_tower.'):
                        state_dict[key[len('vision_tower.'):]] = f.get_tensor(key)
        self.vision_tower.load_state_dict(state_dict, strict=True)
        self.vision_tower.requires_grad_(False)
        self.is_loaded = True

    def load_model(self):
        if self._is_llava_root_checkpoint():
            self._load_llava_root_vision_weights()
            return
        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name)
        self.vision_tower.requires_grad_(False)

        self.is_loaded = True

    def feature_select(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer] # 选择所取的特征层
        if self.select_feature == 'patch':
            image_features = image_features[:, 1:]
        elif self.select_feature == 'cls_patch':
            image_features = image_features
        else:
            raise ValueError(f'Unexpected select feature: {self.select_feature}')
        return image_features

    @torch.no_grad()
    def forward(self, images):
        if type(images) is list:
            image_features = []
            for image in images:
                image_forward_out = self.vision_tower(image.to(device=self.device, dtype=self.dtype).unsqueeze(0), output_hidden_states=True)
                image_feature = self.feature_select(image_forward_out).to(image.dtype)
                image_features.append(image_feature)
        else:
            image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
            image_features = self.feature_select(image_forward_outs).to(images.dtype)
        # print("image features shape")
        # print(image_features.shape)
        return image_features

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2
