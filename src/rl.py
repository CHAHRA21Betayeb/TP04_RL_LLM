"""GRPO training, evaluation, experiment log and report helpers for TP04 (MBPP)."""
from __future__ import annotations
import gc, json, os, time, dataclasses, random
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel
from .reward import mbpp_reward_func, score_completion

MODEL_NAME = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
MAX_NEW = 320          # same generation budget for training and evaluation
SEED = 42


# ------------------------------------------------------------------ model utils
def pick_dtype():
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_tokenizer(name=MODEL_NAME):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def lora_config(r=16, alpha=32):
    return LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ training
def make_grpo_config(output_dir, max_steps, lr, beta, num_generations, grad_accum=4,
                     temperature=1.0, logging_steps=1):
    from trl import GRPOConfig
    dt = pick_dtype()
    kw = dict(
        output_dir=output_dir, max_steps=max_steps, learning_rate=lr, beta=beta,
        num_generations=num_generations,
        per_device_train_batch_size=num_generations,      # 1 prompt x G completions per micro-batch
        gradient_accumulation_steps=grad_accum,
        max_completion_length=MAX_NEW, max_prompt_length=512, temperature=temperature,
        warmup_ratio=0.1, max_grad_norm=1.0, logging_steps=logging_steps,
        save_strategy="no", report_to="none", seed=SEED,
        bf16=(dt == torch.bfloat16), fp16=(dt == torch.float16),
        remove_unused_columns=False,
    )
    valid = {f.name for f in dataclasses.fields(GRPOConfig)}     # tolerate TRL version drift
    dropped = [k for k in kw if k not in valid]
    if dropped:
        print("[info] ignored (not in this TRL version):", dropped)
    return GRPOConfig(**{k: v for k, v in kw.items() if k in valid})


def train_grpo(train_ds, out_dir, max_steps, lr, beta, num_generations, grad_accum=4):
    """Train a LoRA adapter with GRPO using the (unchanged) MBPP reward. Returns log history."""
    from trl import GRPOTrainer
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=pick_dtype())
    args = make_grpo_config(out_dir, max_steps, lr, beta, num_generations, grad_accum)
    trainer = GRPOTrainer(model=model, reward_funcs=mbpp_reward_func, args=args,
                          train_dataset=train_ds, processing_class=tok,
                          peft_config=lora_config())
    trainer.train()
    trainer.save_model(out_dir)                     # LoRA adapter
    hist = list(trainer.state.log_history)
    del trainer, model
    free_gpu()
    return hist


def reward_series(hist):
    """[(step, mean_reward)] extracted from the Trainer log history (any TRL version)."""
    pts = []
    for h in hist:
        key = next((k for k in ("reward", "rewards/mbpp_reward_func/mean") if k in h), None)
        if key is None:
            key = next((k for k in h if k.startswith("rewards/") and k.endswith("/mean")), None)
        if key is not None and h.get("step") is not None and h[key] is not None:
            pts.append((int(h["step"]), float(h[key])))
    return pts


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def _generate(model, tok, prompts, bs=16):
    outs = []
    for i in range(0, len(prompts), bs):
        texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
                 for p in prompts[i:i + bs]]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def evaluate(ds, adapter_dir=None, n=None, bs=16):
    """Greedy evaluation. adapter_dir=None -> untrained base model.
    Returns (summary, per-sample records)."""
    tok = load_tokenizer()
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=pick_dtype())
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    rows = ds if n is None else ds.select(range(min(n, len(ds))))
    outs = _generate(model, tok, [r["prompt"] for r in rows], bs)
    del model
    free_gpu()

    def _score(i):
        r = rows[i]
        s = score_completion(outs[i], r["test_list"], r["test_setup_code"])
        return {"task_id": r["task_id"], "text": r["text"], "tests": r["test_list"],
                "output": outs[i], "code": s["extracted_code"], "passed": s["passed"],
                "total": s["total"], "reward": s["reward"], "syntax_valid": s["syntax_valid"],
                "error": s["error"]}
    with ThreadPoolExecutor(4) as pool:
        recs = list(pool.map(_score, range(len(rows))))
    summary = {
        "n": len(recs),
        "mean_reward": sum(r["reward"] for r in recs) / len(recs),
        "full_pass_rate": sum(r["passed"] == r["total"] for r in recs) / len(recs),
        "syntax_valid_rate": sum(r["syntax_valid"] for r in recs) / len(recs),
    }
    return summary, recs


# ------------------------------------------------------------------ experiments
LOG_COLS = ["run", "changed_param", "learning_rate", "beta", "num_generations", "max_steps",
            "train_reward_last10", "val_mean_reward", "val_full_pass_rate", "minutes"]


def run_experiments(train_ds, val_ds, experiments, steps, log_csv, ckpt_root, val_n=None):
    """One-hyperparameter-at-a-time sweep. Every run is appended to `log_csv`;
    finished runs are skipped, so the cell can be re-run after a Colab disconnect."""
    done = pd.read_csv(log_csv) if os.path.exists(log_csv) else pd.DataFrame(columns=LOG_COLS)
    if "baseline_untrained" not in set(done["run"]):
        s, _ = evaluate(val_ds, None, val_n)
        done.loc[len(done)] = ["baseline_untrained", "-", None, None, None, 0, None,
                               s["mean_reward"], s["full_pass_rate"], 0]
        done.to_csv(log_csv, index=False)
    for e in experiments:
        if e["run"] in set(done["run"]):
            print("skip (already done):", e["run"]); continue
        t0 = time.time()
        out = os.path.join(ckpt_root, e["run"])
        hist = train_grpo(train_ds, out, steps, e["lr"], e["beta"], e["G"])
        rs = reward_series(hist)
        last10 = sum(v for _, v in rs[-10:]) / max(1, len(rs[-10:])) if rs else None
        s, _ = evaluate(val_ds, out, val_n)
        done.loc[len(done)] = [e["run"], e["changed"], e["lr"], e["beta"], e["G"], steps,
                               last10, s["mean_reward"], s["full_pass_rate"],
                               round((time.time() - t0) / 60, 1)]
        done.to_csv(log_csv, index=False)
        json.dump(rs, open(os.path.join(out, "reward_history.json"), "w"))
        print(done.tail(1).to_string(index=False))
    return done


def best_run(done):
    trained = done[done["run"] != "baseline_untrained"]
    return trained.sort_values("val_mean_reward", ascending=False).iloc[0]


# ------------------------------------------------------------------ plots & reports
def plot_reward_curve(series, path, window=5):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps, vals = zip(*series)
    sm = pd.Series(vals).rolling(window, min_periods=1).mean()
    plt.figure(figsize=(7, 4))
    plt.plot(steps, vals, alpha=.35, label="mean reward per step")
    plt.plot(steps, sm, lw=2, label=f"moving average ({window})")
    plt.xlabel("GRPO step"); plt.ylabel("mean unit-test reward"); plt.title("Training reward curve")
    plt.grid(alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_experiments(done, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    plt.bar(done["run"], done["val_mean_reward"], color=["gray"] + ["tab:blue"] * (len(done) - 1))
    plt.xticks(rotation=30, ha="right"); plt.ylabel("validation mean reward")
    plt.title("Experiments (validation set)"); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_before_after(base, final, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["mean_reward", "full_pass_rate", "syntax_valid_rate"]
    x = range(len(names))
    plt.figure(figsize=(6, 4))
    plt.bar([i - .2 for i in x], [base[k] for k in names], .4, label="before (base)")
    plt.bar([i + .2 for i in x], [final[k] for k in names], .4, label="after (GRPO)")
    plt.xticks(list(x), names); plt.ylim(0, 1); plt.title("Test set (500 problems)")
    plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def metrics_table(base, final):
    rows = [("Mean reward (avg fraction of tests passed)", "mean_reward"),
            ("Pass rate (all tests passed)", "full_pass_rate"),
            ("Syntactically valid code", "syntax_valid_rate")]
    t = "| Metric | Before (base model) | After (GRPO) |\n|---|---|---|\n"
    for name, k in rows:
        t += f"| {name} | {base[k]:.3f} | {final[k]:.3f} |\n"
    return t + f"| Number of test problems | {base['n']} | {final['n']} |\n"


def pick_five(recs_final, seed=SEED):
    """3 successes + 2 failures when available (deterministic), so failures are shown."""
    rnd = random.Random(seed)
    ok = [r for r in recs_final if r["passed"] == r["total"]]
    bad = [r for r in recs_final if r["passed"] < r["total"]]
    rnd.shuffle(ok); rnd.shuffle(bad)
    pick = bad[:2] + ok[:3]
    pick += [r for r in (bad[2:] + ok[3:]) if r not in pick][: 5 - len(pick)]
    return pick[:5]


def examples_markdown(recs):
    md = ""
    for i, r in enumerate(recs, 1):
        status = "PASS" if r["passed"] == r["total"] else "FAIL"
        md += (f"### Example {i} ({status}, {r['passed']}/{r['total']} tests)\n\n"
               f"**Task {r['task_id']}:** {r['text']}\n\n"
               f"**Generated code:**\n```python\n{r['code']}\n```\n"
               f"**Tests:** `{r['tests'][0]}` ...\n\n")
        if r["error"] and status == "FAIL":
            md += f"**Error:** `{str(r['error'])[:200]}`\n\n"
    return md


def fill_readme(template, out, mapping):
    s = open(template, encoding="utf-8").read()
    for k, v in mapping.items():
        s = s.replace("{{" + k + "}}", str(v))
    open(out, "w", encoding="utf-8").write(s)
