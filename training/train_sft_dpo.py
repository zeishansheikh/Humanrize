"""Kaggle T4x2 Unsloth Stage 1 (SFT) -> Stage 2 (DPO) -> Q4_K_M GGUF export script.

Usage on Kaggle (after uploading `data/sft_academic.jsonl` & `data/dpo_pairs.jsonl`):
    pip install -q unsloth trl datasets transformers accelerate bitsandbytes
    python training/train_sft_dpo.py \
        --sft-data /kaggle/input/humanizer-data/sft_academic.jsonl \
        --dpo-data /kaggle/input/humanizer-data/dpo_pairs.jsonl \
        --output-dir /kaggle/working/academic-humanizer
"""

from __future__ import annotations

import argparse
import inspect
import os
import shutil
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Unsloth MUST be imported before trl/transformers so kernel patches take effect.
from unsloth import FastLanguageModel, PatchDPOTrainer, is_bfloat16_supported

from datasets import load_dataset
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

MODEL_NAME = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 2048
SYSTEM_PROMPT = (
    "You are an expert academic editor. Rewrite AI-generated drafts into authentic, "
    "high-burstiness scholarly prose while keeping every fact, citation, metric, and "
    "technical term intact. Vary sentence length and clause structure, avoid contractions, "
    "and never use AI cliché transitions."
)


def _format_sft_examples(examples: dict, tokenizer) -> dict[str, list[str]]:
    """Format `(instruction, input, output)` rows using the Llama-3.2 chat template."""
    texts: list[str] = []
    for instruction, ai_input, human_output in zip(
        examples["instruction"], examples["input"], examples["output"]
    ):
        user_msg = f"{instruction.strip()}\n\n{ai_input.strip()}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": human_output.strip()},
        ]
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        texts.append(formatted)
    return {"text": texts}


def _format_dpo_examples(examples: dict, tokenizer) -> dict[str, list[str]]:
    """Format `(prompt, chosen, rejected)` rows to match the Stage 1 chat template."""
    prompts: list[str] = []
    chosens: list[str] = []
    rejecteds: list[str] = []
    eos = tokenizer.eos_token or ""

    for raw_prompt, chosen, rejected in zip(
        examples["prompt"], examples["chosen"], examples["rejected"]
    ):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": raw_prompt.strip()},
        ]
        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(formatted_prompt)
        chosens.append(chosen.strip() + eos)
        rejecteds.append(rejected.strip() + eos)

    return {"prompt": prompts, "chosen": chosens, "rejected": rejecteds}


def _build_sft_trainer(model, tokenizer, dataset, output_dir: Path, epochs: int, batch_size: int):
    """Instantiate TRL SFTTrainer cleanly across recent TRL API versions."""
    use_bf16 = is_bfloat16_supported()
    sft_config_kwargs = dict(
        output_dir=str(output_dir / "sft_checkpoints"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        num_train_epochs=epochs,
        learning_rate=2e-4,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        report_to="none",
        save_strategy="no",
    )

    sft_config_sig = inspect.signature(SFTConfig.__init__).parameters
    if "max_seq_length" in sft_config_sig:
        sft_config_kwargs["max_seq_length"] = MAX_SEQ_LENGTH
    if "dataset_text_field" in sft_config_sig:
        sft_config_kwargs["dataset_text_field"] = "text"

    sft_args = SFTConfig(**sft_config_kwargs)

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict = {
        "model": model,
        "train_dataset": dataset,
        "args": sft_args,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_sig and "dataset_text_field" not in sft_config_sig:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_sig and "max_seq_length" not in sft_config_sig:
        trainer_kwargs["max_seq_length"] = MAX_SEQ_LENGTH

    return SFTTrainer(**trainer_kwargs)


def _build_dpo_trainer(model, tokenizer, dataset, output_dir: Path, epochs: int, batch_size: int):
    """Instantiate TRL DPOTrainer with Unsloth patches."""
    PatchDPOTrainer()
    use_bf16 = is_bfloat16_supported()

    dpo_config_kwargs = dict(
        output_dir=str(output_dir / "dpo_checkpoints"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        warmup_ratio=0.1,
        num_train_epochs=epochs,
        learning_rate=5e-6,
        beta=0.1,
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=10,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        seed=42,
        report_to="none",
        save_strategy="no",
        max_length=MAX_SEQ_LENGTH,
        max_prompt_length=1024,
    )
    dpo_args = DPOConfig(**dpo_config_kwargs)

    trainer_sig = inspect.signature(DPOTrainer.__init__).parameters
    trainer_kwargs: dict = {
        "model": model,
        "ref_model": None,  # Unsloth shares frozen base weights automatically for LoRA
        "args": dpo_args,
        "train_dataset": dataset,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    return DPOTrainer(**trainer_kwargs)


def train_and_export(
    sft_data_path: Path,
    dpo_data_path: Path,
    output_dir: Path,
    sft_epochs: int = 2,
    dpo_epochs: int = 1,
    sft_batch_size: int = 2,
    dpo_batch_size: int = 1,
    skip_dpo: bool = False,
) -> Path:
    """Run Stage 1 SFT, Stage 2 DPO, and export Q4_K_M GGUF for Ollama."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base 4-bit model: {MODEL_NAME}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # ------------------------------------------------------------------
    # Stage 1: Supervised Fine-Tuning (SFT) on AI -> Human academic pairs
    # ------------------------------------------------------------------
    print(f"Loading SFT dataset from: {sft_data_path}")
    sft_raw = load_dataset("json", data_files=str(sft_data_path), split="train")
    sft_dataset = sft_raw.map(
        lambda batch: _format_sft_examples(batch, tokenizer),
        batched=True,
        remove_columns=sft_raw.column_names,
    )

    print("Starting Stage 1: SFTTrainer...")
    sft_trainer = _build_sft_trainer(
        model=model,
        tokenizer=tokenizer,
        dataset=sft_dataset,
        output_dir=output_dir,
        epochs=sft_epochs,
        batch_size=sft_batch_size,
    )
    sft_trainer.train()

    sft_lora_dir = output_dir / "sft_lora"
    model.save_pretrained(str(sft_lora_dir))
    tokenizer.save_pretrained(str(sft_lora_dir))
    print(f"Stage 1 SFT LoRA saved to {sft_lora_dir}")

    # ------------------------------------------------------------------
    # Stage 2: Direct Preference Optimization (DPO) on Desklib pairs
    # ------------------------------------------------------------------
    if not skip_dpo and dpo_data_path.exists():
        print(f"Loading DPO dataset from: {dpo_data_path}")
        dpo_raw = load_dataset("json", data_files=str(dpo_data_path), split="train")
        if len(dpo_raw) > 0:
            dpo_dataset = dpo_raw.map(
                lambda batch: _format_dpo_examples(batch, tokenizer),
                batched=True,
                remove_columns=dpo_raw.column_names,
            )
            print("Starting Stage 2: DPOTrainer...")
            dpo_trainer = _build_dpo_trainer(
                model=model,
                tokenizer=tokenizer,
                dataset=dpo_dataset,
                output_dir=output_dir,
                epochs=dpo_epochs,
                batch_size=dpo_batch_size,
            )
            dpo_trainer.train()
        else:
            print("DPO dataset is empty; skipping Stage 2 DPO.")
    else:
        print("Skipping Stage 2 DPO (skip_dpo=True or dpo_pairs.jsonl missing).")

    final_lora_dir = output_dir / "final_lora"
    model.save_pretrained(str(final_lora_dir))
    tokenizer.save_pretrained(str(final_lora_dir))

    # ------------------------------------------------------------------
    # Export merged model to Q4_K_M GGUF for local Ollama deployment
    # ------------------------------------------------------------------
    gguf_dir = output_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    print(f"Exporting merged model to Q4_K_M GGUF in {gguf_dir}...")
    model.save_pretrained_gguf(
        str(gguf_dir),
        tokenizer,
        quantization_method="q4_k_m",
    )

    # Normalize output filename so it matches training/Modelfile (`academic-humanizer-Q4_K_M.gguf`)
    target_gguf = output_dir / "academic-humanizer-Q4_K_M.gguf"
    exported_ggufs = sorted(gguf_dir.glob("*q4_k_m*.gguf")) + sorted(gguf_dir.glob("*.gguf"))
    if exported_ggufs:
        shutil.copy2(exported_ggufs[0], target_gguf)
        print(f"GGUF ready for Ollama: {target_gguf}")
    else:
        print(f"GGUF export completed inside {gguf_dir}")

    return target_gguf


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsloth SFT + DPO + GGUF export for Llama-3.2-3B.")
    parser.add_argument("--sft-data", type=Path, default=Path("data/sft_academic.jsonl"))
    parser.add_argument("--dpo-data", type=Path, default=Path("data/dpo_pairs.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/academic-humanizer"))
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--dpo-epochs", type=int, default=1)
    parser.add_argument("--sft-batch-size", type=int, default=2)
    parser.add_argument("--dpo-batch-size", type=int, default=1)
    parser.add_argument("--skip-dpo", action="store_true")
    args = parser.parse_args()

    train_and_export(
        sft_data_path=args.sft_data,
        dpo_data_path=args.dpo_data,
        output_dir=args.output_dir,
        sft_epochs=args.sft_epochs,
        dpo_epochs=args.dpo_epochs,
        sft_batch_size=args.sft_batch_size,
        dpo_batch_size=args.dpo_batch_size,
        skip_dpo=args.skip_dpo,
    )


if __name__ == "__main__":
    main()
