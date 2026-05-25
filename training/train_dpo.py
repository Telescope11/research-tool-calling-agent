import argparse
import json

from training.common import (
    add_common_train_args,
    filter_kwargs_for_callable,
    load_jsonl,
    load_training_config,
    positive_int_or_none,
    raise_for_missing_dependencies,
    resolve_model_path,
    save_adapter_status,
)


def format_dpo_example(row):
    completion_prefix = row.get("completion_prefix")
    return {
        "prompt": row.get("prompt", ""),
        "chosen": _completion_text(row.get("chosen", ""), completion_prefix=completion_prefix),
        "rejected": _completion_text(row.get("rejected", ""), completion_prefix=completion_prefix),
    }


def build_preference_rows(rows):
    return [format_dpo_example(row) for row in rows]


def _completion_text(text, completion_prefix=None):
    text = text or ""
    if completion_prefix is not None:
        return f"{completion_prefix}{text}"
    return text if text.startswith(("\n", " ")) else "\n" + text


def train(config, train_limit=0, valid_limit=0, max_steps=0, output_dir="", local_files_only=False, dry_run=False):
    train_rows = build_preference_rows(load_jsonl(config["train_file"], limit=positive_int_or_none(train_limit)))
    valid_rows = build_preference_rows(load_jsonl(config["validation_file"], limit=positive_int_or_none(valid_limit)))
    if dry_run:
        return {"train_rows": len(train_rows), "valid_rows": len(valid_rows), "sample": train_rows[0] if train_rows else {}}

    raise_for_missing_dependencies(["torch", "transformers", "datasets", "peft", "trl"])
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    model_name = resolve_model_path(config["model_name_or_path"], local_files_only=local_files_only)
    reference_model_name = resolve_model_path(
        config["reference_model_name_or_path"],
        local_files_only=local_files_only,
    )
    output_dir = output_dir or config["output_dir"]

    tokenizer = AutoTokenizer.from_pretrained(reference_model_name, trust_remote_code=True, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_for_dpo = AutoModelForCausalLM.from_pretrained(
        reference_model_name,
        trust_remote_code=True,
        local_files_only=local_files_only,
        torch_dtype=torch.bfloat16 if config.get("bf16", True) else None,
        device_map="auto",
    )
    peft_config = None
    if _is_adapter_dir(model_name):
        model = PeftModel.from_pretrained(base_for_dpo, model_name, is_trainable=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=local_files_only,
            torch_dtype=torch.bfloat16 if config.get("bf16", True) else None,
            device_map="auto",
        )
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(config.get("lora_rank", 16)),
            lora_alpha=int(config.get("lora_alpha", 32)),
            lora_dropout=float(config.get("lora_dropout", 0.05)),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
    ref_model = AutoModelForCausalLM.from_pretrained(
        reference_model_name,
        trust_remote_code=True,
        local_files_only=local_files_only,
        torch_dtype=torch.bfloat16 if config.get("bf16", True) else None,
        device_map="auto",
    )
    if config.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    dpo_kwargs = {
        "output_dir": output_dir,
        "learning_rate": float(config.get("learning_rate", 5e-6)),
        "num_train_epochs": float(config.get("num_train_epochs", 1)),
        "per_device_train_batch_size": int(config.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(config.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(config.get("gradient_accumulation_steps", 16)),
        "max_steps": max_steps if max_steps > 0 else -1,
        "beta": float(config.get("beta", 0.1)),
        "max_prompt_length": int(config.get("max_prompt_length", 1024)),
        "max_length": int(config.get("max_length", 2048)),
        "bf16": bool(config.get("bf16", True)),
        "logging_steps": 1,
        "save_steps": 10,
        "eval_steps": 10,
        "report_to": config.get("report_to", "none"),
    }
    args = DPOConfig(**filter_kwargs_for_callable(DPOConfig.__init__, dpo_kwargs))
    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(valid_rows),
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    result = trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    status = {"train_rows": len(train_rows), "valid_rows": len(valid_rows), "train_loss": result.training_loss}
    save_adapter_status(output_dir, status)
    return status


def _is_adapter_dir(path):
    import os

    return os.path.isdir(path) and os.path.exists(os.path.join(path, "adapter_config.json"))


def main():
    parser = add_common_train_args(argparse.ArgumentParser())
    parser.add_argument("--model-name-or-path", default="")
    args = parser.parse_args()
    config = load_training_config(args.config)
    if args.model_name_or_path:
        config["model_name_or_path"] = args.model_name_or_path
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
