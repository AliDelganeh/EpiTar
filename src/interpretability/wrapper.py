import torch
class EpiTarWraper(nn.Module):
    def __init__(self, model, positive_class=1):
        super().__init__()
        self.model = model
        self.positive_class = positive_class

    def with_m6a_forward(self, mirna_ids, mrna_ids, mirna_mask, mrna_mask, epivec):
        logits , *_ = self.model(mirna_ids=mirna_ids,
                                 mrna_ids=mrna_ids,
                                 mirna_mask=mirna_mask,
                                 mrna_mask=mrna_mask,
                                 epivec=epivec,
                                 deterministic=True
                                 )
        return logits

    def without_m6a_forward(self, mirna_ids, mrna_ids, mirna_mask, mrna_mask, epivec,):
        logits , *_ = self.model(mirna_ids=mirna_ids,
                                 mrna_ids=mrna_ids,
                                  mirna_mask=mirna_mask,
                                  mrna_mask = mrna_mask,
                                  epivec=torch.zeros_like(epivec),
                                  deterministic=True
                              )
        return logits