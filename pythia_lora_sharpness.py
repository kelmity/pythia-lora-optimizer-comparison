"""Utilities for running LoRA sharpness experiments on cached Pythia datasets."""

import json
import math
import random
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import clear_output, display
from peft import LoraConfig, TaskType, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

__all__ = [
    "SharpnessAwareMinimization",
    "run_lora_experiment",
    "run_lora_sam_experiment",
]


class SharpnessAwareMinimization(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                self.state[parameter]["old_p"] = parameter.data.clone()
                perturbation = (
                    (torch.pow(parameter, 2) if group["adaptive"] else 1.0)
                    * parameter.grad
                    * scale.to(parameter)
                )
                parameter.add_(perturbation)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                parameter.data = self.state[parameter]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        return torch.norm(
            torch.stack(
                [
                    ((torch.abs(parameter) if group["adaptive"] else 1.0) * parameter.grad)
                    .norm(p=2)
                    .to(shared_device)
                    for group in self.param_groups
                    for parameter in group["params"]
                    if parameter.grad is not None
                ]
            ),
            p=2,
        )


class CausalLmBatchCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        batch = self.tokenizer.pad(
            [{"input_ids": item["input_ids"], "attention_mask": item["attention_mask"]} for item in features],
            padding=True,
            return_tensors="pt",
        )
        max_length = batch["input_ids"].shape[1]
        padded_labels = []
        for item in features:
            label_ids = item["labels"][:max_length]
            pad_length = max_length - len(label_ids)
            if self.tokenizer.padding_side == "left":
                padded = ([-100] * pad_length) + label_ids
            else:
                padded = label_ids + ([-100] * pad_length)
            padded_labels.append(padded)
        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
        return batch


def _run_lora_experiment(
    *,
    tokenized_dataset,
    model_path,
    run_name,
    train_n,
    val_n,
    train_max_tokens,
    probe_max_tokens,
    updates,
    eval_every,
    lr,
    grad_accum_steps,
    train_batch_size,
    eval_batch_size,
    train_eval_batches,
    val_eval_batches,
    probe_batches,
    hessian_samples,
    power_iters,
    rep_num_samples,
    hessian_chunk_size,
    seed,
    use_sam,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path("serious_runs") / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_probe_max_tokens = train_max_tokens if probe_max_tokens is None else probe_max_tokens

    def trim_dataset(dataset, num_rows, max_tokens):
        dataset = dataset.select(range(min(num_rows, len(dataset))))

        def trim_example(example):
            return {
                "input_ids": example["input_ids"][:max_tokens],
                "attention_mask": example["attention_mask"][:max_tokens],
                "labels": example["labels"][:max_tokens],
            }

        return dataset.map(trim_example)

    train_dataset = trim_dataset(tokenized_dataset["train"], train_n, train_max_tokens)
    val_dataset = trim_dataset(tokenized_dataset["validation"], val_n, train_max_tokens)
    train_eval_size = min(len(train_dataset), len(val_dataset))
    train_metric_dataset = train_dataset.shuffle(seed=seed).select(range(train_eval_size))
    val_metric_dataset = val_dataset.shuffle(seed=seed + 2).select(range(train_eval_size))
    probe_dataset_size = min(len(train_dataset), max(probe_batches * eval_batch_size, eval_batch_size))
    train_probe_dataset = train_dataset.shuffle(seed=seed + 1).select(range(probe_dataset_size))

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    batch_collator = CausalLmBatchCollator(tokenizer)
    train_loader_generator = torch.Generator()
    train_loader_generator.manual_seed(seed)

    def build_dataloader(dataset, batch_size=1, shuffle=False, generator=None):
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=batch_collator,
            generator=generator,
        )

    train_loader = build_dataloader(train_dataset, train_batch_size, True, train_loader_generator)
    train_metric_loader = build_dataloader(train_metric_dataset, eval_batch_size, False)
    val_metric_loader = build_dataloader(val_metric_dataset, eval_batch_size, False)
    probe_loader = build_dataloader(train_probe_dataset, eval_batch_size, False)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=["query_key_value"],
    )
    set_seed(seed)
    model = get_peft_model(model, lora_config)

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    model.to(device)

    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    trainable_parameter_count = sum(parameter.numel() for parameter in trainable_parameters)
    if use_sam:
        optimizer = SharpnessAwareMinimization(
            trainable_parameters,
            torch.optim.AdamW,
            rho=0.05,
            lr=lr,
            weight_decay=0.1,
        )
    else:
        optimizer = AdamW(trainable_parameters, lr=lr, weight_decay=0.1)

    trace_probe_bank = []
    for sample_index in range(max(hessian_samples, 1)):
        generator = torch.Generator()
        generator.manual_seed(seed + 10_000 + sample_index)
        sample_probes = []
        for parameter in trainable_parameters:
            probe = torch.empty(parameter.shape, dtype=parameter.dtype)
            probe.bernoulli_(0.5, generator=generator)
            probe.mul_(2).sub_(1)
            sample_probes.append(probe)
        trace_probe_bank.append(sample_probes)

    def move_to_device(batch):
        return {key: value.to(device) for key, value in batch.items()}

    def trim_batch(batch, max_tokens):
        return {key: value[:, :max_tokens] for key, value in batch.items()}

    def shared_eval_batch_count():
        batch_count = min(len(train_metric_loader), len(val_metric_loader))
        if train_eval_batches is not None:
            batch_count = min(batch_count, train_eval_batches)
        if val_eval_batches is not None:
            batch_count = min(batch_count, val_eval_batches)
        return max(batch_count, 1)

    def evaluate_loss(data_loader, max_batches):
        model_was_training = model.training
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        with torch.no_grad():
            for batch_index, batch in enumerate(data_loader):
                if batch_index >= max_batches:
                    break
                batch = move_to_device(batch)
                output = model(**batch)
                token_count = int(batch["labels"].ne(-100).sum().item())
                total_loss += float(output.loss.item()) * token_count
                total_tokens += token_count
        if model_was_training:
            model.train()
        mean_loss = total_loss / max(total_tokens, 1)
        perplexity = math.exp(mean_loss) if mean_loss < 20 else float("inf")
        return mean_loss, perplexity

    def estimate_hessian_trace(batch, num_samples):
        model_was_training = model.training
        model.eval()
        batch = trim_batch(batch, effective_probe_max_tokens)
        batch = move_to_device(batch)
        num_samples = max(1, min(num_samples, len(trace_probe_bank)))
        chunk_size = max(1, hessian_chunk_size)
        trace_values = []

        for start in range(0, num_samples, chunk_size):
            end = min(start + chunk_size, num_samples)
            output = model(**batch)
            loss = output.loss
            gradients = torch.autograd.grad(loss, trainable_parameters, create_graph=True)
            probe_chunk = [[probe.to(device) for probe in sample] for sample in trace_probe_bank[start:end]]

            for local_index, probes in enumerate(probe_chunk):
                gradient_vector_product = sum((grad * probe).sum() for grad, probe in zip(gradients, probes))
                hessian_vector_product = torch.autograd.grad(
                    gradient_vector_product,
                    trainable_parameters,
                    retain_graph=local_index < len(probe_chunk) - 1,
                )
                trace_values.append(
                    sum((hvp * probe).sum().item() for hvp, probe in zip(hessian_vector_product, probes))
                )
                del gradient_vector_product, hessian_vector_product, probes

            del probe_chunk, gradients, loss, output
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if model_was_training:
            model.train()
        return float(np.mean(trace_values))

    def estimate_top_hessian_eigenvalue(batch, num_power_iterations):
        model_was_training = model.training
        model.eval()
        batch = trim_batch(batch, effective_probe_max_tokens)
        batch = move_to_device(batch)
        output = model(**batch)
        loss = output.loss
        gradients = torch.autograd.grad(loss, trainable_parameters, create_graph=True)
        vectors = [torch.randn_like(parameter) for parameter in trainable_parameters]

        def normalize(vectors_to_normalize):
            norm = torch.sqrt(sum((vector.float() ** 2).sum() for vector in vectors_to_normalize)).item()
            return [vector / (norm + 1e-12) for vector in vectors_to_normalize]

        vectors = normalize(vectors)
        top_eigenvalue = np.nan
        for iteration in range(num_power_iterations):
            gradient_vector_product = sum((grad * vector).sum() for grad, vector in zip(gradients, vectors))
            hessian_vector_product = torch.autograd.grad(
                gradient_vector_product,
                trainable_parameters,
                retain_graph=iteration < num_power_iterations - 1,
            )
            numerator = sum((hvp * vector).sum() for hvp, vector in zip(hessian_vector_product, vectors))
            denominator = sum((vector * vector).sum() for vector in vectors).clamp_min(1e-12)
            top_eigenvalue = float((numerator / denominator).item())
            vectors = normalize([hvp.detach() for hvp in hessian_vector_product])
        if model_was_training:
            model.train()
        return top_eigenvalue

    def compute_hidden_state_metrics(batch, num_samples, probe_batch_index):
        model_was_training = model.training
        model.eval()
        batch = trim_batch(batch, effective_probe_max_tokens)
        batch = move_to_device(batch)
        with torch.no_grad():
            output = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                output_hidden_states=True,
            )
        hidden_states = output.hidden_states
        valid_mask = batch["attention_mask"].view(-1).bool().cpu()
        metric_values = {}

        for layer_index, hidden_state in enumerate(hidden_states):
            hidden_state = hidden_state.detach().cpu()
            width = hidden_state.shape[-1]
            layer_vectors = hidden_state.view(-1, width)[valid_mask]
            if layer_vectors.shape[0] < 2:
                continue
            if layer_vectors.shape[0] > num_samples:
                sampling_generator = torch.Generator(device="cpu")
                sampling_generator.manual_seed(seed + 20_000 + probe_batch_index * 1_000 + layer_index)
                sample_indices = torch.randperm(
                    layer_vectors.shape[0],
                    generator=sampling_generator,
                )[:num_samples]
                layer_vectors = layer_vectors[sample_indices]

            matrix = layer_vectors.float().numpy()
            row_count = matrix.shape[0]
            normalized = matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8, None)
            sum_vector = normalized.sum(axis=0)
            average_cosine = (np.dot(sum_vector, sum_vector) - row_count) / (row_count * (row_count - 1))
            metric_values[f"layer_{layer_index}_avg_cosine"] = float(average_cosine)

            centered = matrix - matrix.mean(axis=0, keepdims=True)
            _, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
            singular_values_sq = singular_values * singular_values
            total_energy = np.sum(singular_values_sq)
            if total_energy == 0:
                anisotropy = 0.0
                effective_dimensionality = 1.0
            else:
                anisotropy = float(singular_values_sq[0] / total_energy)
                effective_dimensionality = float(total_energy ** 2 / np.sum(singular_values_sq * singular_values_sq))
            metric_values[f"layer_{layer_index}_anisotropy_centered"] = anisotropy
            metric_values[f"layer_{layer_index}_effective_dim_centered"] = effective_dimensionality

        if model_was_training:
            model.train()
        return metric_values

    def compute_metric_correlations(history_frame):
        rows = []
        curvature_columns = ["hessian_trace", "hessian_trace_per_param", "hessian_top_eig"]
        representation_columns = [column for column in history_frame.columns if column.startswith("layer_")]

        for representation_column in representation_columns:
            match = re.match(r"layer_(\d+)_(.+)", representation_column)
            if not match:
                continue
            layer_index = int(match.group(1))
            representation_metric = match.group(2)

            for curvature_column in curvature_columns:
                pair = history_frame[[curvature_column, representation_column]].dropna()
                if len(pair) < 5:
                    continue
                if pair[curvature_column].nunique() < 2 or pair[representation_column].nunique() < 2:
                    continue
                rows.append(
                    {
                        "layer": layer_index,
                        "rep_metric": representation_metric,
                        "hessian_stat": curvature_column,
                        "pearson": pair[curvature_column].corr(pair[representation_column], method="pearson"),
                        "spearman": pair[curvature_column].corr(pair[representation_column], method="spearman"),
                        "points": len(pair),
                    }
                )

        return pd.DataFrame(rows)

    def detect_overfit_start(history_frame):
        best_index = history_frame["val_loss"].idxmin()
        best_step = int(history_frame.loc[best_index, "step"])
        last_step = int(history_frame["step"].iloc[-1])
        if last_step > best_step and float(history_frame["val_loss"].iloc[-1]) > float(history_frame.loc[best_index, "val_loss"]):
            return best_step
        return None

    def iterate_batches_forever(data_loader):
        while True:
            for batch in data_loader:
                yield batch

    def render_experiment_dashboard(history_frame, correlation_frame):
        clear_output(wait=True)
        figure, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes[0, 0].plot(history_frame["step"], history_frame["train_loss"], marker="o", label="train_loss")
        axes[0, 0].plot(history_frame["step"], history_frame["val_loss"], marker="o", label="val_loss")
        axes[0, 0].legend()
        axes[0, 0].set_title("Loss")
        axes[0, 1].plot(history_frame["step"], history_frame["train_ppl"], marker="o", label="train_ppl")
        axes[0, 1].plot(history_frame["step"], history_frame["val_ppl"], marker="o", label="val_ppl")
        axes[0, 1].legend()
        axes[0, 1].set_title("Perplexity")
        axes[0, 2].plot(history_frame["step"], history_frame["gen_gap_loss"], marker="o", label="gen_gap_loss")
        axes[0, 2].legend()
        axes[0, 2].set_title("Generalization Gap")
        axes[1, 0].plot(history_frame["step"], history_frame["hessian_trace"], marker="o", label="trace")
        axes[1, 0].plot(history_frame["step"], history_frame["hessian_top_eig"], marker="o", label="top eig")
        axes[1, 0].legend()
        axes[1, 0].set_title("Approx Hessian")

        anisotropy_columns = sorted(
            [column for column in history_frame.columns if column.endswith("anisotropy_centered")],
            key=lambda column: int(column.split("_")[1]),
        )
        if anisotropy_columns:
            image = axes[1, 1].imshow(
                history_frame[anisotropy_columns].to_numpy().T,
                aspect="auto",
                origin="lower",
                cmap="viridis",
            )
            axes[1, 1].set_title("Layer Anisotropy")
            axes[1, 1].set_ylabel("layer")
            axes[1, 1].set_xlabel("checkpoint")
            plt.colorbar(image, ax=axes[1, 1], fraction=0.046, pad=0.04)

        effective_dim_columns = sorted(
            [column for column in history_frame.columns if column.endswith("effective_dim_centered")],
            key=lambda column: int(column.split("_")[1]),
        )
        if effective_dim_columns:
            image = axes[1, 2].imshow(
                history_frame[effective_dim_columns].to_numpy().T,
                aspect="auto",
                origin="lower",
                cmap="magma",
            )
            axes[1, 2].set_title("Layer Effective Dim")
            axes[1, 2].set_ylabel("layer")
            axes[1, 2].set_xlabel("checkpoint")
            plt.colorbar(image, ax=axes[1, 2], fraction=0.046, pad=0.04)

        plt.tight_layout()
        display(figure)
        plt.close(figure)

        best_val_index = history_frame["val_loss"].idxmin()
        summary = {
            "last_step": int(history_frame["step"].iloc[-1]),
            "best_val_step": int(history_frame.loc[best_val_index, "step"]),
            "best_val_loss": float(history_frame.loc[best_val_index, "val_loss"]),
            "current_train_loss": float(history_frame["train_loss"].iloc[-1]),
            "current_val_loss": float(history_frame["val_loss"].iloc[-1]),
            "current_gap": float(history_frame["gen_gap_loss"].iloc[-1]),
            "overfit_from_step": detect_overfit_start(history_frame),
        }
        display(pd.DataFrame([summary]))
        display(
            history_frame[
                [
                    "step",
                    "train_loss",
                    "val_loss",
                    "gen_gap_loss",
                    "hessian_trace",
                    "hessian_trace_per_param",
                    "hessian_top_eig",
                ]
            ].tail(10)
        )
        if not correlation_frame.empty:
            display(correlation_frame.sort_values("pearson", ascending=False).head(15))

    history_rows = []

    def evaluate_checkpoint(step):
        eval_batch_count = shared_eval_batch_count()
        train_loss, train_ppl = evaluate_loss(train_metric_loader, max_batches=eval_batch_count)
        val_loss, val_ppl = evaluate_loss(val_metric_loader, max_batches=eval_batch_count)
        probe_iterator = iter(probe_loader)
        trace_weighted_sum = 0.0
        trace_total_tokens = 0
        top_eigenvalues = []
        representation_sums = {}
        probe_count = 0

        for probe_batch_index in range(probe_batches):
            try:
                probe_batch = next(probe_iterator)
            except StopIteration:
                break
            probe_tokens = int(trim_batch(probe_batch, effective_probe_max_tokens)["labels"].ne(-100).sum().item())
            trace_value = estimate_hessian_trace(probe_batch, num_samples=hessian_samples)
            trace_weighted_sum += trace_value * probe_tokens
            trace_total_tokens += probe_tokens
            top_eigenvalues.append(estimate_top_hessian_eigenvalue(probe_batch, power_iters))
            representation_metrics = compute_hidden_state_metrics(
                probe_batch,
                rep_num_samples,
                probe_batch_index,
            )
            for key, value in representation_metrics.items():
                representation_sums[key] = representation_sums.get(key, 0.0) + value
            probe_count += 1

        representation_means = {key: value / max(probe_count, 1) for key, value in representation_sums.items()}
        hessian_trace = (trace_weighted_sum / trace_total_tokens) if trace_total_tokens else np.nan
        row = {
            "step": step,
            "train_loss": train_loss,
            "train_ppl": train_ppl,
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "gen_gap_loss": val_loss - train_loss,
            "hessian_trace": float(hessian_trace) if trace_total_tokens else np.nan,
            "hessian_trace_per_param": float(hessian_trace / max(trainable_parameter_count, 1)) if trace_total_tokens else np.nan,
            "hessian_top_eig": float(np.mean(top_eigenvalues)) if top_eigenvalues else np.nan,
        }
        row.update(representation_means)
        return row

    history_rows.append(evaluate_checkpoint(0))
    history_frame = pd.DataFrame(history_rows)
    correlation_frame = compute_metric_correlations(history_frame)
    history_frame.to_csv(output_dir / "history.csv", index=False)
    correlation_frame.to_csv(output_dir / "correlations.csv", index=False)
    render_experiment_dashboard(history_frame, correlation_frame)

    if use_sam:
        print("Launching component checks...")
        try:
            model.eval()
            test_batch = next(iter(train_loader))
            print("1/4 Eval & Perplexity check...")
            _ = evaluate_loss(train_metric_loader, max_batches=1)
            print("2/4 Hessian metric check...")
            _ = estimate_hessian_trace(test_batch, num_samples=min(2, hessian_samples))
            _ = estimate_top_hessian_eigenvalue(test_batch, num_power_iterations=min(2, power_iters))
            print("3/4 Hidden-state metric check...")
            _ = compute_hidden_state_metrics(
                test_batch,
                num_samples=min(128, rep_num_samples),
                probe_batch_index=0,
            )
            print("4/4 SAM two-step check...")
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_1 = model(**move_to_device(test_batch)).loss
            loss_1.backward()
            optimizer.first_step(zero_grad=True)
            loss_2 = model(**move_to_device(test_batch)).loss
            loss_2.backward()
            optimizer.second_step(zero_grad=True)
            print("All components are working.")
            if torch.cuda.is_available():
                peak_memory_gb = torch.cuda.max_memory_allocated() / 1024**3
                print(f"Peak VRAM: {peak_memory_gb:.2f} GB")
                torch.cuda.empty_cache()
        except Exception as error:
            print(f"Component check failed: {error}")
            return None, None, model

    train_iterator = iterate_batches_forever(train_loader)
    start_time = time.time()
    progress_bar = tqdm(range(1, updates + 1), total=updates, desc="Training updates", dynamic_ncols=True)

    for step in progress_bar:
        model.train()
        optimizer.zero_grad(set_to_none=True)

        if use_sam:
            step_batches = [move_to_device(next(train_iterator)) for _ in range(grad_accum_steps)]
            step_loss = 0.0
            for batch in step_batches:
                loss = model(**batch).loss / grad_accum_steps
                loss.backward()
                step_loss += float(loss.item())
            optimizer.first_step(zero_grad=True)
            for batch in step_batches:
                loss = model(**batch).loss / grad_accum_steps
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
            optimizer.second_step(zero_grad=True)
        else:
            step_loss = 0.0
            for _ in range(grad_accum_steps):
                batch = move_to_device(next(train_iterator))
                loss = model(**batch).loss / grad_accum_steps
                loss.backward()
                step_loss += float(loss.item())
            torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
            optimizer.step()

        progress_bar.set_postfix(step_loss=f"{step_loss:.4f}", refresh=False)

        if step % eval_every == 0 or step == updates:
            row = evaluate_checkpoint(step)
            row["train_loss_step"] = step_loss
            row["elapsed_min"] = (time.time() - start_time) / 60.0
            history_rows.append(row)
            history_frame = pd.DataFrame(history_rows)
            correlation_frame = compute_metric_correlations(history_frame)
            history_frame.to_csv(output_dir / "history.csv", index=False)
            correlation_frame.to_csv(output_dir / "correlations.csv", index=False)
            (output_dir / "last_row.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
            progress_bar.set_postfix(
                step_loss=f"{step_loss:.4f}",
                train_loss=f"{row['train_loss']:.4f}",
                val_loss=f"{row['val_loss']:.4f}",
                refresh=False,
            )
            render_experiment_dashboard(history_frame, correlation_frame)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    progress_bar.close()
    model.save_pretrained(output_dir / "final_adapter")
    tokenizer.save_pretrained(output_dir / "final_adapter")
    print("Finished")
    print("history:", output_dir / "history.csv")
    print("correlations:", output_dir / "correlations.csv")
    print("adapter:", output_dir / "final_adapter")
    return history_frame, correlation_frame, model


def run_lora_experiment(
    tokenized_dataset,
    model_path,
    run_name="lora_experiment",
    train_n=2000,
    val_n=2048,
    train_max_tokens=512,
    probe_max_tokens=None,
    updates=300,
    eval_every=10,
    lr=2e-4,
    grad_accum_steps=8,
    train_batch_size=1,
    eval_batch_size=2,
    train_eval_batches=None,
    val_eval_batches=200,
    probe_batches=32,
    hessian_samples=16,
    power_iters=5,
    rep_num_samples=1024,
    hessian_chunk_size=4,
    seed=42,
):
    return _run_lora_experiment(
        tokenized_dataset=tokenized_dataset,
        model_path=model_path,
        run_name=run_name,
        train_n=train_n,
        val_n=val_n,
        train_max_tokens=train_max_tokens,
        probe_max_tokens=probe_max_tokens,
        updates=updates,
        eval_every=eval_every,
        lr=lr,
        grad_accum_steps=grad_accum_steps,
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        train_eval_batches=train_eval_batches,
        val_eval_batches=val_eval_batches,
        probe_batches=probe_batches,
        hessian_samples=hessian_samples,
        power_iters=power_iters,
        rep_num_samples=rep_num_samples,
        hessian_chunk_size=hessian_chunk_size,
        seed=seed,
        use_sam=False,
    )


def run_lora_sam_experiment(
    tokenized_dataset,
    model_path,
    run_name="lora_sam_experiment",
    train_n=2000,
    val_n=2048,
    train_max_tokens=512,
    probe_max_tokens=None,
    updates=300,
    eval_every=10,
    lr=2e-4,
    grad_accum_steps=8,
    train_batch_size=1,
    eval_batch_size=2,
    train_eval_batches=None,
    val_eval_batches=200,
    probe_batches=32,
    hessian_samples=16,
    power_iters=5,
    rep_num_samples=1024,
    hessian_chunk_size=4,
    seed=42,
):
    return _run_lora_experiment(
        tokenized_dataset=tokenized_dataset,
        model_path=model_path,
        run_name=run_name,
        train_n=train_n,
        val_n=val_n,
        train_max_tokens=train_max_tokens,
        probe_max_tokens=probe_max_tokens,
        updates=updates,
        eval_every=eval_every,
        lr=lr,
        grad_accum_steps=grad_accum_steps,
        train_batch_size=train_batch_size,
        eval_batch_size=eval_batch_size,
        train_eval_batches=train_eval_batches,
        val_eval_batches=val_eval_batches,
        probe_batches=probe_batches,
        hessian_samples=hessian_samples,
        power_iters=power_iters,
        rep_num_samples=rep_num_samples,
        hessian_chunk_size=hessian_chunk_size,
        seed=seed,
        use_sam=True,
    )


