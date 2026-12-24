"""Loss functions for hierarchical ForestCLIP training.

Includes symmetric InfoNCE, hierarchical cross-entropy, supervised contrastive loss, and hierarchy consistency."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPContrastiveLoss(nn.Module):
    """Compute symmetric InfoNCE loss."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        logits = torch.matmul(image_features, text_features.t()) / self.temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.t(), labels)
        return (loss_i2t + loss_t2i) / 2


class HierarchicalCrossEntropyLoss(nn.Module):
    """Compute weighted cross-entropy across the four taxonomy levels.
    
    The default weights are level0=0.1, family=0.2, genus=0.3, and species=0.4."""

    def __init__(self, weights: dict = None, label_smoothing: float = 0.1):
        super().__init__()
        self.weights = weights or {
            "level0": 0.1,
            "family": 0.2,
            "genus": 0.3,
            "species": 0.4,
        }
        self.label_smoothing = label_smoothing

    def forward(self, logits: dict, labels: dict) -> torch.Tensor:
        total_loss = 0.0
        for level in self.weights:
            lvl_logits = logits[level].float()
            lvl_labels = labels[level].to(lvl_logits.device)
            total_loss += self.weights[level] * F.cross_entropy(
                lvl_logits, lvl_labels, label_smoothing=self.label_smoothing)
        return total_loss


class SupervisedContrastiveLoss(nn.Module):
    """Pull embeddings of samples from the same species together with a supervised contrastive objective."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, species_labels: torch.Tensor) -> torch.Tensor:
        features = F.normalize(features, dim=-1)
        sim = torch.matmul(features, features.t()) / self.temperature  # [B, B]

        # Mark samples of the same species as positive pairs.
        species_labels = species_labels.to(features.device)
        mask = species_labels.unsqueeze(0) == species_labels.unsqueeze(1)  # [B, B]
        mask.fill_diagonal_(False)  # Exclude each sample from its own positive set.

        if mask.sum() == 0:
            return torch.tensor(0.0, device=features.device)

        # exp(sim)
        exp_sim = torch.exp(sim)

        # Compute the denominator over all samples.
        denom = exp_sim.sum(dim=1, keepdim=True)

        # Compute the numerator over positive pairs.
        pos_sim = (exp_sim * mask.float()).sum(dim=1)  # [B]

        # Compute the loss only for samples with at least one positive pair.
        has_pos = mask.sum(dim=1) > 0
        if has_pos.sum() == 0:
            return torch.tensor(0.0, device=features.device)

        loss = -torch.log(pos_sim[has_pos] / denom[has_pos].squeeze() + 1e-8).mean()
        return loss


class HierarchicalConsistencyLoss(nn.Module):
    """Regularize predictions across adjacent taxonomy levels with a KL-divergence loss.
    
    This legacy variant requires equal class dimensions and is retained for compatibility. Prefer LabelAwareHierarchicalConsistencyLoss."""

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: dict,
        labels: dict,
        genus_to_species_map: dict = None,
    ) -> torch.Tensor:
        if genus_to_species_map is None:
            loss = 0.0
            n_pairs = 0
            level_pairs = [("level0", "family"), ("family", "genus"), ("genus", "species")]
            for high, low in level_pairs:
                if logits[high].shape[-1] != logits[low].shape[-1]:
                    continue
                p_high = F.softmax(logits[high].float(), dim=-1)
                p_low = F.softmax(logits[low].float(), dim=-1)
                kl_hl = F.kl_div(p_high.log(), p_low, reduction="batchmean")
                kl_lh = F.kl_div(p_low.log(), p_high, reduction="batchmean")
                loss += (kl_hl + kl_lh) / 2
                n_pairs += 1
            return loss / max(n_pairs, 1) if n_pairs > 0 else torch.tensor(0.0, device=next(iter(logits.values())).device)
        return torch.tensor(0.0, device=next(iter(logits.values())).device)


class LabelAwareHierarchicalConsistencyLoss(nn.Module):
    """Compute label-aware hierarchy consistency by aggregating fine-grained probabilities into parent classes.
    
    The hierarchy maps are built from the training text queries."""

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: dict,
        hierarchy_maps: dict = None,
    ) -> torch.Tensor:
        """Compute the label-aware hierarchy consistency loss.
        
        Args:
            logits: Mapping from taxonomy level to class logits.
            hierarchy_maps: Optional parent-index maps for adjacent taxonomy levels.
        
        Returns:
            A scalar loss."""
        if hierarchy_maps is None:
            return torch.tensor(0.0, device=next(iter(logits.values())).device)

        device = next(iter(logits.values())).device
        loss = 0.0
        n_pairs = 0

        # species → genus
        s2g = hierarchy_maps.get("species_to_genus", None)
        if s2g is not None and "species" in logits and "genus" in logits:
            s2g = s2g.to(device)
            sp_prob = F.softmax(logits["species"].float(), dim=-1)         # [B, Ns]
            # Aggregate species probabilities into genus bins with scatter_add.
            num_genus = logits["genus"].shape[-1]
            sp_agg = torch.zeros(sp_prob.shape[0], num_genus, device=device)
            sp_agg.scatter_add_(1, s2g.unsqueeze(0).expand(sp_prob.shape[0], -1), sp_prob)
            sp_agg = sp_agg.clamp(min=1e-8)
            ge_prob = F.softmax(logits["genus"].float(), dim=-1).clamp(min=1e-8)
            loss += (F.kl_div(sp_agg.log(), ge_prob, reduction="batchmean")
                     + F.kl_div(ge_prob.log(), sp_agg, reduction="batchmean")) / 2
            n_pairs += 1

        # genus → family
        g2f = hierarchy_maps.get("genus_to_family", None)
        if g2f is not None and "genus" in logits and "family" in logits:
            g2f = g2f.to(device)
            ge_prob = F.softmax(logits["genus"].float(), dim=-1)
            num_family = logits["family"].shape[-1]
            ge_agg = torch.zeros(ge_prob.shape[0], num_family, device=device)
            ge_agg.scatter_add_(1, g2f.unsqueeze(0).expand(ge_prob.shape[0], -1), ge_prob)
            ge_agg = ge_agg.clamp(min=1e-8)
            fa_prob = F.softmax(logits["family"].float(), dim=-1).clamp(min=1e-8)
            loss += (F.kl_div(ge_agg.log(), fa_prob, reduction="batchmean")
                     + F.kl_div(fa_prob.log(), ge_agg, reduction="batchmean")) / 2
            n_pairs += 1

        # family → level0
        f2l = hierarchy_maps.get("family_to_level0", None)
        if f2l is not None and "family" in logits and "level0" in logits:
            f2l = f2l.to(device)
            fa_prob = F.softmax(logits["family"].float(), dim=-1)
            num_l0 = logits["level0"].shape[-1]
            fa_agg = torch.zeros(fa_prob.shape[0], num_l0, device=device)
            fa_agg.scatter_add_(1, f2l.unsqueeze(0).expand(fa_prob.shape[0], -1), fa_prob)
            fa_agg = fa_agg.clamp(min=1e-8)
            l0_prob = F.softmax(logits["level0"].float(), dim=-1).clamp(min=1e-8)
            loss += (F.kl_div(fa_agg.log(), l0_prob, reduction="batchmean")
                     + F.kl_div(l0_prob.log(), fa_agg, reduction="batchmean")) / 2
            n_pairs += 1

        return loss / max(n_pairs, 1) if n_pairs > 0 else torch.tensor(0.0, device=device)


class ForestMSILoss(nn.Module):
    """Combine the MSI contrastive, hierarchical classification, supervised contrastive, and consistency losses."""

    def __init__(
        self,
        temperature: float = 0.07,
        supcon_temperature: float = 0.1,
        label_smoothing: float = 0.1,
        w_clip: float = 1.0,
        w_hce: float = 1.0,
        w_sup: float = 0.5,
        w_cons: float = 0.3,
        label_aware_cons: bool = False,
    ):
        super().__init__()
        self.w_clip = w_clip
        self.w_hce = w_hce
        self.w_sup = w_sup
        self.w_cons = w_cons
        self.label_aware_cons = label_aware_cons

        self.clip_loss = CLIPContrastiveLoss(temperature=temperature)
        self.hce_loss = HierarchicalCrossEntropyLoss(label_smoothing=label_smoothing)
        self.sup_loss = SupervisedContrastiveLoss(temperature=supcon_temperature)
        if label_aware_cons:
            self.cons_loss = LabelAwareHierarchicalConsistencyLoss()
        else:
            self.cons_loss = HierarchicalConsistencyLoss()

    def forward(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        logits: dict,
        labels: dict,
        use_hce: bool = True,
        use_sup: bool = True,
        use_cons: bool = True,
        hierarchy_maps: dict = None,
    ) -> dict:
        loss_dict = {}

        if self.w_clip > 0:
            loss_clip = self.clip_loss(image_features, text_features)
            loss_dict["clip"] = loss_clip.item()
            total = self.w_clip * loss_clip
        else:
            total = image_features.new_zeros(())
            loss_dict["clip"] = 0.0

        if use_hce:
            loss_hce = self.hce_loss(logits, labels)
            loss_dict["hierarchical_ce"] = loss_hce.item()
            total += self.w_hce * loss_hce

        if use_sup:
            loss_sup = self.sup_loss(image_features, labels["species"])
            loss_dict["supervised_contrastive"] = loss_sup.item()
            total += self.w_sup * loss_sup

        if use_cons:
            if self.label_aware_cons and isinstance(self.cons_loss, LabelAwareHierarchicalConsistencyLoss):
                loss_cons = self.cons_loss(logits, hierarchy_maps)
            else:
                loss_cons = self.cons_loss(logits, labels)
            loss_dict["hierarchical_consistency"] = loss_cons.item()
            total += self.w_cons * loss_cons

        loss_dict["total"] = total.item()
        return total, loss_dict
