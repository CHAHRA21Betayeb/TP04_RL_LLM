"""Streamlit demo: describe a Python function -> the GRPO-trained model writes it.
Everything runs locally with YOUR trained model (no external API).
Run from the repo root:  streamlit run app/app.py
"""
import os, sys
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prompts import build_messages
from src.reward import extract_python_code, evaluate_code_against_tests

DEFAULT_MODEL = os.environ.get(
    "MODEL_ID",
    "chahrazad-fntic/qwen2.5-coder-0.5b-mbpp-grpo"
)
st.set_page_config(page_title="MBPP GRPO Code Generator", page_icon="🧪")
st.title("🧪 Python code generator (trained with GRPO)")
st.caption("TP04 – Reinforcement Learning for LLMs · model: Qwen2.5-Coder-0.5B + LoRA/GRPO")

model_id = st.sidebar.text_input("Model (HF Hub id or local folder)", DEFAULT_MODEL)
use_4bit = st.sidebar.checkbox("Load in 4-bit (GPU + bitsandbytes only)", value=False)
max_new = st.sidebar.slider("Max new tokens", 64, 512, 320, 32)


@st.cache_resource(show_spinner="Loading the trained model...")
def load(model_id: str, four_bit: bool):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    kw = {}
    if four_bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True,
                                                       bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = "auto"
    else:
        kw["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    if "device_map" not in kw:
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    return tok, model.eval()


task = st.text_area("Describe what the function should do",
                    "Write a function that returns the largest number in a list.", height=100)
fname = st.text_input("Function name (optional)", "largest_num")
tests = st.text_area("Optional unit tests (one `assert` per line) to check the answer",
                     "assert largest_num([3, 9, 2]) == 9\nassert largest_num([-5, -1, -10]) == -1",
                     height=80)

if st.button("Generate", type="primary"):
    tok, model = load(model_id, use_4bit)
    messages = build_messages(task, fname.strip())
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt").to(model.device)
    with st.spinner("Generating..."), torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    answer = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    code = extract_python_code(answer)
    st.subheader("Model answer")
    st.code(code, language="python")
    test_lines = [t for t in tests.splitlines() if t.strip()]
    if test_lines:
        res = evaluate_code_against_tests(code, test_lines)
        st.subheader(f"Unit tests: {res['passed']}/{res['total']} passed (reward = {res['reward']:.2f})")
        for r in res["results"]:
            st.write(("✅ " if r["passed"] else "❌ ") + f"`{r['test']}`"
                     + ("" if r["passed"] else f" — {r['error']}"))
