import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
from transformers.models.bert.configuration_bert import BertConfig
from peft import get_peft_model, LoraConfig, TaskType

class Prepare:
  def __init__(self, target_module, model_path, tokenizer_path=None):
      self.target_module = target_module

      self.model_path= model_path
      if self.model_path == None:
        model_path = "buetnlpbio/birna-bert"

      self.tokenizer_path= model_path
      if self.tokenizer_path == None:
        tokenizer_path = "buetnlpbio/birna-bert"

  @classmethod
  def load_BERT(self):
      config = BertConfig.from_pretrained(self.model_path)
      model = AutoModelForMaskedLM.from_pretrained(
        self.model_path,
        config=config,
        trust_remote_code=True
        )
      model.cls = torch.nn.Identify()
      return model

  def prepare_tokenizer(self):
    tokenizer = AutoTokenizer.from_pretrained(
      self.tokenizer_path,
      trust_remote_code=True
      )

    if tokenizer.pad_token is None:
      tokenizer.pad_token = tokenizer.eos_token if tokenizer.eos_token is not None else tokenizer.unk_token

    return tokenizer


  def _apply_lora(self, model):
      config = LoraConfig(
          r=32,
          lora_alpha=16,
          lora_dropout=0.1,
          bias="none",
          task_type=TaskType.FEATURE_EXTRACTION,
          target_module=self.target_module,
          )

      return get_peft_model(model, config)

  def prepare_bert(self):

      model = self.load_BERT()
      device = "cuda" if torch.cuda.is_available() else "cpu"
      model = model.to(device)

      #Apply Lora
      model = self._apply_lora(model)

      return model

if __name__ == "main":
    mrna_bert = Prepare(target_module = ['wo', 'gated_layers', 'Wqkv'])
    mirna_bert = Prepare(target_module = ['wo', 'gated_layers', 'Wqkv'])

    mrna_model = mrna_bert.prepare_bert()
    mirna_model = mirna_bert.prepare_bert()

    print("=" * 50)
    print("mRNA BERT")
    total_params = sum(p.numel() for p in mrna_model.parameters())
    print(f"Total parameters: {total_params}")
    trainable_params = sum(p.numel() for p in mrna_model.parameters() if p.requires_grad)
    print(f"total trainable_parameters: {trainable_params}")
    print(f"BiRNA BERT hidden size: {mrna_bert.config.hidden_size}")
    print("=" * 50)