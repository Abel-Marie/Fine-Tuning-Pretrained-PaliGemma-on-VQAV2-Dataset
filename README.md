# Fine-Tuning PaliGemma on VQAv2

> Fine-tunes Google's **PaliGemma 3B** vision-language model on the **VQAv2** visual question answering benchmark using Hugging Face `transformers` + `peft` (LoRA on a 4-bit quantized base).

![Sample output](Screenshot%20from%202024-06-04%2017-53-47.png)

## What this does

- Loads the pre-trained `google/paligemma-3b-pt-224` model (SigLIP-So400m image encoder + Gemma-2B text decoder).
- Loads a 10% slice of `HuggingFaceM4/VQAv2`, splits a small portion off for fine-tuning (fast iteration).
- Two fine-tuning paths shown in the notebook:
  1. **Full fine-tune** of the language model — vision tower and projector frozen.
  2. **PEFT / LoRA on a 4-bit quantized base** — trains a fraction of parameters, fits on consumer GPUs.
- Demonstrates inference on a sample image + question.

## Files

| File | What |
|---|---|
| `Fine_tune_PaliGemma.ipynb` | End-to-end fine-tuning + inference notebook. |
| `requirements.txt` | Python dependencies. |
| `Screenshot from 2024-06-04 *.png` | Output samples from the notebook. |
| `LICENSE` | MIT. |

## Install

```bash
git clone https://github.com/Abel-Marie/Fine-Tuning-Pretrained-PaliGemma-on-VQAV2-Dataset.git
cd Fine-Tuning-Pretrained-PaliGemma-on-VQAV2-Dataset
pip install -r requirements.txt
```

## Dataset preparation

```python
from datasets import load_dataset

ds = load_dataset("HuggingFaceM4/VQAv2", split="train[:10%]")
ds = ds.remove_columns(
    ["question_type", "answers", "answers_type", "image_id", "question_id"]
)
split_ds = ds.train_test_split(test_size=0.05)
# Use the small 5% split for fast demo training; switch to split_ds["train"]
# for full-scale fine-tuning.
train_ds = split_ds["test"]
```

## Loading the processor

```python
from transformers import PaliGemmaProcessor

model_id = "google/paligemma-3b-pt-224"
processor = PaliGemmaProcessor.from_pretrained(model_id)
```

## Data collation

```python
import torch

device = "cuda"
image_token = processor.tokenizer.convert_tokens_to_ids("<image>")

def collate_fn(examples):
    texts = ["answer " + example["question"] for example in examples]
    labels = [example["multiple_choice_answer"] for example in examples]
    images = [example["image"].convert("RGB") for example in examples]
    tokens = processor(
        text=texts,
        images=images,
        suffix=labels,
        return_tensors="pt",
        padding="longest",
        tokenize_newline_separately=False,
    )
    return tokens.to(torch.bfloat16).to(device)
```

## Path 1 — Full fine-tune (vision tower frozen)

```python
from transformers import PaliGemmaForConditionalGeneration

model = PaliGemmaForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16
).to(device)

for p in model.vision_tower.parameters():
    p.requires_grad = False
for p in model.multi_modal_projector.parameters():
    p.requires_grad = False
```

```python
from transformers import TrainingArguments, Trainer

args = TrainingArguments(
    num_train_epochs=2,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    warmup_steps=2,
    learning_rate=2e-5,
    weight_decay=1e-6,
    adam_beta2=0.999,
    logging_steps=100,
    optim="adamw_hf",
    save_strategy="steps",
    save_steps=1000,
    save_total_limit=1,
    output_dir="paligemma_vqav2",
    bf16=True,
    report_to=["tensorboard"],
    remove_unused_columns=False,
    dataloader_pin_memory=False,
    push_to_hub=True,
)

trainer = Trainer(
    model=model, train_dataset=train_ds, data_collator=collate_fn, args=args
)
trainer.train()
trainer.push_to_hub()
```

## Path 2 — PEFT / LoRA on a 4-bit quantized base

PEFT lets you fine-tune large models on consumer hardware by training only a small adapter while keeping the base model frozen.

```python
from transformers import BitsAndBytesConfig
from peft import get_peft_model, LoraConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_type=torch.bfloat16,
)

lora_config = LoraConfig(
    r=8,
    target_modules=["q_proj", "o_proj", "k_proj", "v_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

model = PaliGemmaForConditionalGeneration.from_pretrained(
    model_id, quantization_config=bnb_config, device_map={"": 0}
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
```

## Inference

```python
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from PIL import Image
import requests

# Replace with your own fine-tuned checkpoint after pushing to the Hub.
model_id = "google/paligemma-3b-pt-224"
model = PaliGemmaForConditionalGeneration.from_pretrained(model_id)
processor = AutoProcessor.from_pretrained(model_id)

prompt = "What is on the flower?"
image_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/bee.jpg?download=true"
raw_image = Image.open(requests.get(image_url, stream=True).raw)

inputs = processor(prompt, raw_image, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=20)
print(processor.decode(output[0], skip_special_tokens=True)[len(prompt):])
```

## Results

![Inference output](Screenshot%20from%202024-06-04%2017-57-54.png)

> _Replace the screenshots with your own (image, question, model answer) examples after fine-tuning._

## Acknowledgements

- **Google** for releasing [PaliGemma](https://huggingface.co/google/paligemma-3b-pt-224).
- **Hugging Face M4** for the VQAv2 mirror.
- **`peft`** + **`bitsandbytes`** for the LoRA / 4-bit quantization tooling.

## License

[MIT](LICENSE) © 2025 Abel Marie Shiferaw
