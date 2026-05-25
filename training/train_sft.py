import argparse
import json
from pathlib import Path

from training.common import (
    add_common_train_args,
    load_jsonl,
    load_training_config,
    positive_int_or_none,
    raise_for_missing_dependencies,
    resolve_model_path,
    save_adapter_status,
)


def format_sft_example(row):
    if row.get("format") == "tool_call_json":
        return f"{row.get('prompt', '')}{row.get('completion', '')}\n<|end|>"
    parts = []
    for message in row.get("messages", []):
        role = message.get("role", "")
        if role == "assistant" and message.get("tool_calls"):
            parts.append("<|assistant|>")
            parts.append("<tool_call>")
            parts.append(json.dumps(message["tool_calls"], ensure_ascii=False, sort_keys=True))
            parts.append("</tool_call>")
        elif role == "tool":
            name = message.get("name", "tool")
            parts.append(f"<|tool|>")
            parts.append(f"<tool_response name=\"{name}\">")
            parts.append(message.get("content", ""))
            parts.append("</tool_response>")
        else:
            parts.append(f"<|{role}|>")
            parts.append(message.get("content", ""))
    parts.append("<|end|>")
    return "\n".join(parts)


def build_text_rows(rows):
    return [{"text": format_sft_example(row)} for row in rows]


def train(config, train_limit=0, valid_limit=0, max_steps=0, output_dir="", local_files_only=False, dry_run=False):
    train_rows = build_text_rows(load_jsonl(config["train_file"], limit=positive_int_or_none(train_limit)))
    valid_rows = build_text_rows(load_jsonl(config["validation_file"], limit=positive_int_or_none(valid_limit)))
    if dry_run:
        return {"train_rows": len(train_rows), "valid_rows": len(valid_rows), "sample": train_rows[0]["text"] if train_rows else ""}

    raise_for_missing_dependencies(["torch", "transformers", "datasets", "peft"])
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments

    model_name = resolve_model_path(config["model_name_or_path"], local_files_only=local_files_only)
    output_dir = output_dir or config["output_dir"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=local_files_only,
        torch_dtype=torch.bfloat16 if config.get("bf16", True) else None,
        device_map="auto",
    )
    if config.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(config.get("lora_rank", 16)),
        lora_alpha=int(config.get("lora_alpha", 32)),
        lora_dropout=float(config.get("lora_dropout", 0.05)),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)

    max_seq_length = int(config.get("max_seq_length", 2048))

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_seq_length)

    train_dataset = Dataset.from_list(train_rows).map(tokenize, batched=True, remove_columns=["text"])
    valid_dataset = Dataset.from_list(valid_rows).map(tokenize, batched=True, remove_columns=["text"])

    args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=float(config.get("learning_rate", 2e-5)),
        num_train_epochs=float(config.get("num_train_epochs", 2)),
        per_device_train_batch_size=int(config.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(config.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 16)),
        max_steps=max_steps if max_steps > 0 else -1,
        bf16=bool(config.get("bf16", True)),
        logging_steps=1,
        save_steps=10,
        eval_steps=10,
        report_to=config.get("report_to", "none"),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    result = trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    status = {"train_rows": len(train_rows), "valid_rows": len(valid_rows), "train_loss": result.training_loss}
    save_adapter_status(output_dir, status)
    return status


def main():
    parser = add_common_train_args(argparse.ArgumentParser())
    args = parser.parse_args()
    config = load_training_config(args.config)
    status = train(
        config,
        train_limit=args.train_limit,
        valid_limit=args.valid_limit,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
        local_files_only=args.local_files_only,
        dry_run=args.dry_run,
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
