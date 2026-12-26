import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiTaskLoss(nn.Module):
    def __init__(self, use_focal:bool, use_jsd:bool, w_pos, w_neg):
        """
        Args:
            beta: control tradeoff between maximum liklihood and KL Divergence (in mrna_vib)
            beta2: control tradeoff between maximum liklihood and KL Divergence (in mrna_vib)
            gamma: Focuse parameter
            w_pos: pos pairs weight
            w_neg: neg pairs weight
            use_focal: determine use focal loss or BCE
            use_jsd : determine use jsd or not 
        """
        super(MultiTaskLoss, self).__init__()

        self.use_focal = use_focal
        self.use_jsd = use_jsd

        self.register_buffer("alpha_weight", torch.tensor([w_pos, w_neg]))

    def _compute_jsd(self, h_pooled, z_pooled, critic):
        """
        Computes JSD Mutual Information lower bound I_JSD

        Args:
            z_poold: the pooled representation after compressed with vib (batch, latent_dim)
            h_mir: the pooled representation after cross attention(batch, h_dim)
            critic: critic descrimentor network
        """
        #join distribution
        joint_distrub = critic(z_pooled, h_pooled)
        
        #marginal distribution
        batchsize = z_pooled.size(0)
        permution = torch.randperm(batchsize, device=z_pooled.device)
        shuffle_distrub = critic(z_pooled[permution], h_pooled)

        #Jensen Shannon MI
        jsd = F.softplus(-joint_distrub).mean() + F.softplus(shuffle_distrub).mean()
        
        return jsd

    def _compute_kl_div(self, mu, logvar, mask=None):
        logvar = torch.clamp(logvar, min=-30.0, max=30.0)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim = -1)

        if mask is not None:
            mask = mask.float().to(device=kl.device, dtype=kl.dtype)
            kl = (kl * mask).sum() / mask.sum().clamp_min(1.0)

        else:
            kl = torch.mean(kl)

        return kl

    def _compute_binary_cross_entropy(self, logits, labels):
        binary_loss = F.binary_cross_entropy_with_logits(logits.view(-1), 
                                                          labels.float().view(-1))

        return binary_loss.mean()


    def _compute_focal_loss(self, logits, labels, gamma):
        """
        Args:
            logits: the raw outputs before apply softmax shape = (batch, num_class)
            labels: shape = (batch, 1)
        """

        bce = F.binary_cross_entropy_with_logits(logits.view(-1), labels.float().squeeze(-1), reduction="none")
        pt = torch.exp(-bce)

        alpha = torch.zeros_like(labels, dtype=torch.float32)
        alpha = torch.where(labels == 1, self.alpha_weight[0].to(alpha.dtype), alpha)
        alpha = torch.where(labels == 0, self.alpha_weight[1].to(alpha.dtype), alpha)
        focal_loss = alpha * (1.0 - pt).pow(gamma) * bce
        return focal_loss.mean()

    def forward(self, logits, labels, mu1, logvar1, mu2, logvar2, gamma=None, beta1=0.0, beta2=0.0,
                 lambda1=0.0, lambda2=0.0, z1_pooled=None, h1_pooled=None, z2_pooled=None, h2_pooled=None,
                 mask1=None, mask2=None, critic1=None, critic2=None):
       
        if self.use_focal:
            cl_loss = self._compute_focal_loss(logits, labels, gamma)
        else:
            cl_loss = self._compute_binary_cross_entropy(logits, labels)

        mrna_kl_loss = self._compute_kl_div(mu1, logvar1, mask1)
        mirna_kl_loss = self._compute_kl_div(mu2, logvar2, mask2)

        total_loss = cl_loss + beta1 * mirna_kl_loss + beta2 * mrna_kl_loss

        if self.use_jsd:
            jsd_mirna = self._compute_jsd(z1_pooled, h1_pooled, critic1)
            jsd_mrna = self._compute_jsd(z2_pooled, h2_pooled, critic2,)
            total_loss = total_loss + lambda1 * jsd_mirna + lambda2 * jsd_mrna

        return total_loss, mirna_kl_loss, mrna_kl_loss, cl_loss
