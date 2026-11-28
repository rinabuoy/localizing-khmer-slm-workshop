# Workshop 4: Localizing Khmer Small Language Models

**Date:** Saturday, 28 November 2026
**Speaker:** Rina Buoy, PhD ([academy.rinabuoy.com](https://academy.rinabuoy.com))

This workshop covers how to adapt a small multimodal language model to Khmer. The slides explain the theory. Two Colab notebooks then fine-tune **Qwen3.5-0.8B** with LoRA using [Unsloth](https://github.com/unslothai/unsloth): one for English→Khmer machine translation and one for Khmer handwriting OCR.

## Contents

| File | Description |
|------|-------------|
| `Localizing Khmer Small Language Models.pdf` | Workshop slides (60 pages) |
| `Qwen3_5_(0_8B)_MT.ipynb` | Hands-on: fine-tune Qwen3.5-0.8B for English→Khmer translation |
| `Qwen3_5_(0_8B)_OCR.ipynb` | Hands-on: fine-tune Qwen3.5-0.8B to transcribe handwritten Khmer images |

## Slide topics

1. What is a (large) language model?
2. Language model architectures: RNNs, Transformers, attention
3. Sampling and temperature
4. Tokens and embeddings, including why Khmer uses more tokens than English
5. LLM training with cross-entropy loss
6. Pretraining
7. Mid-training
8. Post-training and alignment: SFT and instruction tuning
9. Parameter-efficient fine-tuning: LoRA and QLoRA
10. Hands-on demo

## Hands-on notebooks

Both notebooks follow the same pipeline:

1. Install Unsloth and its dependencies
2. Load `unsloth/Qwen3.5-0.8B` with `FastVisionModel` (16-bit LoRA)
3. Attach LoRA adapters (`r = 16`) to the vision and language layers
4. Convert the dataset into the chat/conversation format
5. Run inference before training to get a baseline
6. Train with TRL's `SFTTrainer` (learning rate `2e-4`)
7. Run inference again to compare with the baseline
8. Save the LoRA adapters, with optional merged 16-bit or GGUF export

### Machine translation (`Qwen3_5_(0_8B)_MT.ipynb`)

- **Dataset:** [`SeyhaLite/Translate-English-Khmer-All`](https://huggingface.co/datasets/SeyhaLite/Translate-English-Khmer-All), first 10,000 rows
- **Task:** text only. The prompt is *"Translate the following English text to Khmer."*

### OCR (`Qwen3_5_(0_8B)_OCR.ipynb`)

- **Dataset:** [`SoyVitou/khmer-handwritten-dataset-4.2k`](https://huggingface.co/datasets/SoyVitou/khmer-handwritten-dataset-4.2k)
- **Task:** image to text. The prompt is *"Transcribe the Khmer text from this image."*
- Uses `UnslothVisionDataCollator`

## Running the notebooks

The notebooks are built for **Google Colab** and run on a free Tesla T4 GPU.

1. Upload a notebook to [Colab](https://colab.research.google.com/), or open it from GitHub.
2. Go to **Runtime → Change runtime type** and select a **T4 GPU**.
3. Click **Runtime → Run all**.

To push models to the Hugging Face Hub, replace `YOUR_HF_TOKEN` and `YOUR_USERNAME` in the save cells. Get a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). Don't commit real tokens to this repo.

## Acknowledgements

- Notebooks are adapted from the [Unsloth notebooks](https://github.com/unslothai/notebooks)
- Base model: [Qwen3.5](https://huggingface.co/unsloth/Qwen3.5-0.8B)
- Datasets: SeyhaLite (translation) and SoyVitou (handwriting)
