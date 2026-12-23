import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModel, CLIPTokenizer, CLIPVisionModel, CLIPVisionConfig
from transformers import logging as hf_logging
import logging
hf_logging.set_verbosity_error()


def adapt_patch_embedding_channels(weight: torch.Tensor, target_in_channels: int) -> torch.Tensor:
    """Adapt patch-embedding weights to a target channel count by copying existing channels and initializing added channels from the channel mean."""
    if weight.ndim != 4:
        raise ValueError(f"Expected 4D patch embedding weight, got shape {tuple(weight.shape)}")

    out_channels, source_in_channels, kernel_h, kernel_w = weight.shape
    if source_in_channels == target_in_channels:
        return weight.clone()

    adapted = torch.zeros(
        out_channels,
        target_in_channels,
        kernel_h,
        kernel_w,
        device=weight.device,
        dtype=weight.dtype,
    )
    shared_channels = min(source_in_channels, target_in_channels)
    adapted[:, :shared_channels, :, :] = weight[:, :shared_channels, :, :]

    if target_in_channels > source_in_channels:
        channel_mean = weight.mean(dim=1, keepdim=True)
        for channel_idx in range(source_in_channels, target_in_channels):
            adapted[:, channel_idx, :, :] = channel_mean.squeeze(1)

    return adapted


def get_clip_vision_embeddings(model: CLIPVisionModel):
    """Return the CLIP vision embedding module across supported Transformers versions."""
    if hasattr(model, "vision_model") and hasattr(model.vision_model, "embeddings"):
        return model.vision_model.embeddings
    if hasattr(model, "embeddings"):
        return model.embeddings
    raise AttributeError("CLIPVisionModel has neither vision_model.embeddings nor embeddings")






class CLIPViT224(nn.Module):
    """GGT ViT adapted to 224×224. Loads GGT pretrained patch_embed weights
    and interpolates position embeddings. Supports Optical (3-4ch) and MSI (12ch)."""

    def __init__(self, clip_model_name="artifacts/pretrained/CLIP/clip-vit-base-patch16",
                 in_channels=3, ggt_checkpoint_path="artifacts/pretrained/GGTClip/GGT_6M.pth",
                 patch_size=16, local_files_only=True):
        super().__init__()
        # ── Build ViT with standard 224 resolution ──
        config = CLIPVisionConfig.from_pretrained(clip_model_name, local_files_only=local_files_only)
        config.image_size = 224
        config.patch_size = patch_size
        self.model = CLIPVisionModel(config)

        num_patches = (224 // patch_size) ** 2
        num_positions = num_patches + 1  # +CLS

        # ── Adapt patch embedding for target in_channels ──
        embeddings = get_clip_vision_embeddings(self.model)
        original_embedding = embeddings.patch_embedding.weight  # [768, 3, P, P]
        new_embedding = adapt_patch_embedding_channels(original_embedding, in_channels)
        embeddings.patch_embedding = nn.Conv2d(
            in_channels, 768, kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size), bias=False,
        )
        embeddings.patch_embedding.weight = nn.Parameter(new_embedding)

        # ── Interpolate position embeddings 2 → num_positions ──
        embeddings.position_embedding = nn.Embedding(num_positions, 768)
        embeddings.register_buffer("position_ids", torch.arange(num_positions).expand((1, -1)))

        # ── Load GGT pretrained weights ──
        ggt_ckpt = torch.load(ggt_checkpoint_path, map_location="cpu")
        ggt_state = ggt_ckpt.get("model_state_dict", ggt_ckpt)

        # Map GGT keys → our keys
        loaded = 0
        for key, param in self.model.state_dict().items():
            ggt_key = f"temporal_extractor.clip_vit.model.vision_model.{key}"
            if ggt_key in ggt_state:
                ggt_val = ggt_state[ggt_key]
                if ggt_val.shape == param.shape:
                    param.copy_(ggt_val)
                    loaded += 1

        # Interpolate position embeddings from GGT (2) → target (num_positions)
        ggt_pos_key = "temporal_extractor.clip_vit.model.vision_model.embeddings.position_embedding.weight"
        if ggt_pos_key in ggt_state:
            src_pos = ggt_state[ggt_pos_key].float()  # [2, 768]
            if src_pos.size(0) == 2 and num_positions > 2:
                # CLS stays, patch position interpolated
                cls_token = src_pos[0:1]
                patch_token = src_pos[1:2]
                # Repeat and reshape for bicubic interpolation
                patch_side = int(num_patches ** 0.5)
                patch_reshaped = patch_token.view(1, 1, 1, 768).permute(3, 0, 1, 2)  # [768, 1, 1, 1]
                interp = F.interpolate(patch_reshaped, size=(patch_side, patch_side),
                                       mode='bicubic', align_corners=False)
                interp_flat = interp.squeeze(1).flatten(1).permute(1, 0)  # [num_patches, 768]
                embeddings.position_embedding.weight.data = torch.cat([cls_token, interp_flat], dim=0)

        print(f"[GGT-224] in_ch={in_channels} patch={patch_size} "
              f"pos={num_positions} ({loaded} weights loaded from GGT)")

    def forward(self, x):
        x = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False, antialias=True)
        outputs = self.model(x)
        return outputs.last_hidden_state[:, 0, :], outputs.last_hidden_state[:, 1:]  # CLS + patches
    





class AuxiliaryEncoder(nn.Module):
    """Encode geographic coordinates, terrain, soil moisture, and bioclimatic variables."""
    def __init__(self, hidden_dim=256, out_dim=256):
        super().__init__()
        
        # Feature-group encoders.
        self.geo_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim),  # longitude, latitude, elevation
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.terrain_encoder = nn.Sequential(
            nn.Linear(2, hidden_dim),  # slope, aspect
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.soil_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim),  # soil_moisture_0_5cm, soil_moisture_5_15cm, soil_moisture_15_30cm
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.bio_encoder = nn.Sequential(
            nn.Linear(19, hidden_dim),  # bio01-bio19
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        # Fuse the feature groups.
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU()
        )
        
        # Initialize the weights.
        self._init_weights()
        
    def _init_weights(self):
        """Initialize module parameters."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
    def forward(self, x):
        """Encode normalized auxiliary variables.

Args:
    x: Tensor with shape [B, num_features].

Returns:
    Encoded features with shape [B, out_dim]."""
        
        # Split the input features.
        geo_features = x[:, :3]  # Geographic features.
        terrain_features = x[:, 3:5]  # Terrain features.
        soil_features = x[:, 5:8]  # Soil-moisture features.
        bio_features = x[:, 8:]  # Bioclimatic features.
        
        # Encode each feature group.
        geo_encoded = self.geo_encoder(geo_features)
        terrain_encoded = self.terrain_encoder(terrain_features)
        soil_encoded = self.soil_encoder(soil_features)
        bio_encoded = self.bio_encoder(bio_features)
        
        # Fuse the feature groups.
        combined = torch.cat([
            geo_encoded,
            terrain_encoded,
            soil_encoded,
            bio_encoded
        ], dim=1)
        
        features = self.fusion(combined)
        return features


class MixedTextEncoder(nn.Module):
    """Join taxonomy-level text fields and encode them with the CLIP text model."""
    def __init__(self, clip_model_name="openai/clip-vit-base-patch16", sep_token=" / ", local_files_only=False):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(
            clip_model_name,
            local_files_only=local_files_only,
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            clip_model_name,
            local_files_only=local_files_only,
        )
        self.sep_token = sep_token

    def forward(self, text_data):
        """Encode taxonomy text records.

Args:
    text_data: Batch of dictionaries containing taxonomy fields.

Returns:
    Text features with shape [B, 512]."""
        # Concatenate taxonomy-level text fields.
        mixed_texts = [
            self.sep_token.join([
                item['level0'],
                item['level1_family'],
                item['level2_genus'],
                item['level3_species']
            ]) for item in text_data
        ]
        device = next(self.parameters()).device
        inputs = self.tokenizer(mixed_texts, padding=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = self.text_encoder(**inputs)
        return outputs.pooler_output  # [B, 512]








class AuxiliaryNormalizer(nn.Module):
    """Normalize auxiliary features to [-1, 1] using the supplied validity mask."""
    def __init__(self):
        super().__init__()
        # Define the feature order for consistent processing.
        self.geo_fields = ['longitude', 'latitude', 'elevation']
        self.terrain_fields = ['slope', 'aspect']
        self.soil_fields = ['soil_moisture_0_5cm', 'soil_moisture_5_15cm', 'soil_moisture_15_30cm']
        self.bio_fields = [f'bio{i:02d}' for i in range(1, 20)]
        self.all_fields = self.geo_fields + self.terrain_fields + self.soil_fields + self.bio_fields
        
    def forward(self, x, mask):
        """Normalize a batch of auxiliary-feature dictionaries.

Args:
    x: Batch of dictionaries containing numeric features.
    mask: Validity mask with shape [B, num_features].

Returns:
    Normalized feature tensor with shape [B, num_features]."""
        batch_size = len(x)
        device = mask.device
        
        # Convert dictionary values to tensors and handle missing values.
        features = []
        for sample in x:
            sample_features = []
            for field in self.all_fields:
                value = sample[field]
                # Use zero when a value is missing or masked out.
                if value is None:
                    sample_features.append(0.0)
                else:
                    try:
                        sample_features.append(float(value))
                    except (ValueError, TypeError):
                        # Use zero and log a warning when conversion fails.
                        logging.warning(f"无法转换字段 {field} 的值 {value} 为浮点数，使用0替代")
                        sample_features.append(0.0)
            features.append(sample_features)
        
        # Convert the values to a tensor with shape [B, num_features].
        features = torch.tensor(features, dtype=torch.float32, device=device)
        
        # Use the mask to replace missing values with zero.
        features = features * mask
        
        # Compute statistics for each feature using valid values only.
        min_vals = []
        max_vals = []
        eps = 1e-6
        
        for i in range(features.shape[1]):
            feature_col = features[:, i]
            mask_col = mask[:, i]
            valid_values = feature_col[mask_col]
            
            if len(valid_values) > 0:
                min_val = valid_values.min()
                max_val = valid_values.max()
                
                # Handle features whose maximum equals their minimum.
                if abs(max_val - min_val) < eps:
                    max_val = min_val + 1.0
            else:
                # Use a safe default when a feature has no valid values.
                min_val = 0.0
                max_val = 1.0
            
            min_vals.append(min_val)
            max_vals.append(max_val)
        
        min_vals = torch.tensor(min_vals, dtype=torch.float32, device=device)
        max_vals = torch.tensor(max_vals, dtype=torch.float32, device=device)
        
        # Normalize values to [-1, 1].
        normalized = 2.0 * ((features - min_vals) / (max_vals - min_vals + eps)) - 1.0
        
        # Keep missing values at zero.
        normalized = normalized * mask
        
        return normalized
