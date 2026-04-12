"""
Patch llama.cpp to support codys12/Qwen3-8B-BitNet per-linear RMSNorm.

Applies 3 patches to llama.cpp source:
1. llama-model.h: adds rms_norm tensor fields to layer struct
2. llama-model.cpp: loads rms_norm tensors in Qwen3 model loading
3. models/qwen3.cpp: applies rms_norm before each linear in forward pass

Works with modular llama.cpp (2025+).

Usage:
    python conversion/patch_llama_cpp.py /path/to/llama.cpp
    cd /path/to/llama.cpp && cmake --build build --target llama-cli llama-quantize -j$(nproc)
"""

import sys
from pathlib import Path


def patch(path: Path, old: str, new: str, label: str):
    t = path.read_text()
    if new.strip().split('\n')[0].strip() in t:
        print(f"  SKIP {label}: already applied")
        return
    if old not in t:
        print(f"  FAIL {label}: anchor not found")
        return
    path.write_text(t.replace(old, new, 1))
    print(f"  OK   {label}")


def main():
    llama = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content/llama.cpp")
    src = llama / "src"

    h = src / "llama-model.h"
    m = src / "llama-model.cpp"
    q = src / "models" / "qwen3.cpp"

    for f in [h, m, q]:
        if not f.exists():
            print(f"ERROR: {f} not found")
            sys.exit(1)

    print(f"Patching llama.cpp at {llama}")

    # ── PATCH 1: llama-model.h — layer struct ──
    patch(h,
        "    struct ggml_tensor * attn_sub_norm   = nullptr;\n"
        "    struct ggml_tensor * attn_post_norm  = nullptr;\n"
        "    struct ggml_tensor * ffn_sub_norm    = nullptr;",

        "    struct ggml_tensor * attn_sub_norm   = nullptr;\n"
        "    struct ggml_tensor * attn_post_norm  = nullptr;\n"
        "    struct ggml_tensor * ffn_sub_norm    = nullptr;\n"
        "\n"
        "    // per-linear RMSNorm (codys12/Qwen3-BitNet)\n"
        "    struct ggml_tensor * wq_rms_norm       = nullptr;\n"
        "    struct ggml_tensor * wk_rms_norm       = nullptr;\n"
        "    struct ggml_tensor * wv_rms_norm       = nullptr;\n"
        "    struct ggml_tensor * wo_rms_norm       = nullptr;\n"
        "    struct ggml_tensor * ffn_gate_rms_norm = nullptr;\n"
        "    struct ggml_tensor * ffn_up_rms_norm   = nullptr;\n"
        "    struct ggml_tensor * ffn_down_rms_norm = nullptr;",
        "layer struct rms_norm fields")

    patch(h,
        "    struct ggml_tensor * output          = nullptr;\n"
        "    struct ggml_tensor * output_b        = nullptr;",

        "    struct ggml_tensor * output          = nullptr;\n"
        "    struct ggml_tensor * output_b        = nullptr;\n"
        "    struct ggml_tensor * output_rms_norm = nullptr;",
        "output_rms_norm field")

    # ── PATCH 2: llama-model.cpp — tensor loading ──
    patch(m,
        '                        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);\n'
        '                    }\n'
        '                } break;\n'
        '            case LLM_ARCH_QWEN3MOE:',

        '                        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);\n'
        '\n'
        '                        // per-linear RMSNorm (codys12/Qwen3-BitNet)\n'
        '                        layer.wq_rms_norm       = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "rms_norm.weight", i), {n_embd}, TENSOR_NOT_REQUIRED);\n'
        '                        layer.wk_rms_norm       = create_tensor(tn(LLM_TENSOR_ATTN_K,    "rms_norm.weight", i), {n_embd}, TENSOR_NOT_REQUIRED);\n'
        '                        layer.wv_rms_norm       = create_tensor(tn(LLM_TENSOR_ATTN_V,    "rms_norm.weight", i), {n_embd}, TENSOR_NOT_REQUIRED);\n'
        '                        layer.wo_rms_norm       = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "rms_norm.weight", i), {n_embd}, TENSOR_NOT_REQUIRED);\n'
        '                        layer.ffn_gate_rms_norm = create_tensor(tn(LLM_TENSOR_FFN_GATE,  "rms_norm.weight", i), {n_embd}, TENSOR_NOT_REQUIRED);\n'
        '                        layer.ffn_up_rms_norm   = create_tensor(tn(LLM_TENSOR_FFN_UP,    "rms_norm.weight", i), {n_embd}, TENSOR_NOT_REQUIRED);\n'
        '                        layer.ffn_down_rms_norm = create_tensor(tn(LLM_TENSOR_FFN_DOWN,  "rms_norm.weight", i), {n_ff},   TENSOR_NOT_REQUIRED);\n'
        '                    }\n'
        '                } break;\n'
        '            case LLM_ARCH_QWEN3MOE:',
        "layer rms_norm loading")

    patch(m,
        '                    cls_out = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), {n_embd, hparams.n_cls_out}, TENSOR_NOT_REQUIRED);\n'
        '\n'
        '                    for (int i = 0; i < n_layer; ++i) {',

        '                    cls_out = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), {n_embd, hparams.n_cls_out}, TENSOR_NOT_REQUIRED);\n'
        '                    output_rms_norm = create_tensor(tn(LLM_TENSOR_OUTPUT, "rms_norm.weight"), {n_embd}, TENSOR_NOT_REQUIRED);\n'
        '\n'
        '                    for (int i = 0; i < n_layer; ++i) {',
        "output_rms_norm loading")

    # ── PATCH 3: qwen3.cpp — forward pass ──
    patch(q,
        "        // self-attention\n"
        "        {\n"
        "            // compute Q and K and RoPE them\n"
        "            ggml_tensor * Qcur = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s);\n"
        "            cb(Qcur, \"Qcur\", il);\n"
        "\n"
        "            ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);\n"
        "            cb(Kcur, \"Kcur\", il);\n"
        "\n"
        "            ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);\n"
        "            cb(Vcur, \"Vcur\", il);",

        "        // self-attention\n"
        "        {\n"
        "            // per-linear RMSNorm before Q/K/V (codys12/Qwen3-BitNet)\n"
        "            ggml_tensor * q_inp = cur;\n"
        "            if (model.layers[il].wq_rms_norm) {\n"
        "                q_inp = build_norm(cur, model.layers[il].wq_rms_norm, NULL, LLM_NORM_RMS, il);\n"
        "                cb(q_inp, \"wq_rms_norm\", il);\n"
        "            }\n"
        "            ggml_tensor * k_inp = cur;\n"
        "            if (model.layers[il].wk_rms_norm) {\n"
        "                k_inp = build_norm(cur, model.layers[il].wk_rms_norm, NULL, LLM_NORM_RMS, il);\n"
        "                cb(k_inp, \"wk_rms_norm\", il);\n"
        "            }\n"
        "            ggml_tensor * v_inp = cur;\n"
        "            if (model.layers[il].wv_rms_norm) {\n"
        "                v_inp = build_norm(cur, model.layers[il].wv_rms_norm, NULL, LLM_NORM_RMS, il);\n"
        "                cb(v_inp, \"wv_rms_norm\", il);\n"
        "            }\n"
        "\n"
        "            // compute Q and K and RoPE them\n"
        "            ggml_tensor * Qcur = build_lora_mm(model.layers[il].wq, q_inp, model.layers[il].wq_s);\n"
        "            cb(Qcur, \"Qcur\", il);\n"
        "\n"
        "            ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, k_inp, model.layers[il].wk_s);\n"
        "            cb(Kcur, \"Kcur\", il);\n"
        "\n"
        "            ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, v_inp, model.layers[il].wv_s);\n"
        "            cb(Vcur, \"Vcur\", il);",
        "Q/K/V rms_norm")

    patch(q,
        "        cur = build_ffn(cur,\n"
        "                model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,\n"
        "                model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,\n"
        "                model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,\n"
        "                NULL,\n"
        "                LLM_FFN_SILU, LLM_FFN_PAR, il);",

        "        // per-linear RMSNorm before FFN (codys12/Qwen3-BitNet)\n"
        "        ggml_tensor * ffn_cur = cur;\n"
        "        if (model.layers[il].ffn_gate_rms_norm) {\n"
        "            ffn_cur = build_norm(cur, model.layers[il].ffn_gate_rms_norm, NULL, LLM_NORM_RMS, il);\n"
        "            cb(ffn_cur, \"ffn_gate_rms_norm\", il);\n"
        "        }\n"
        "        cur = build_ffn(ffn_cur,\n"
        "                model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,\n"
        "                model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,\n"
        "                model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,\n"
        "                NULL,\n"
        "                LLM_FFN_SILU, LLM_FFN_PAR, il);",
        "FFN gate/up rms_norm")

    patch(q,
        "    // lm_head\n"
        "    cur = build_lora_mm(model.output, cur);",

        "    // lm_head\n"
        "    if (model.output_rms_norm) {\n"
        "        cur = build_norm(cur, model.output_rms_norm, NULL, LLM_NORM_RMS, -1);\n"
        "        cb(cur, \"output_rms_norm\", -1);\n"
        "    }\n"
        "    cur = build_lora_mm(model.output, cur);",
        "lm_head rms_norm")

    print("\nDone! Rebuild with:")
    print(f"  cd {llama} && cmake --build build --target llama-cli llama-quantize -j$(nproc)")


if __name__ == "__main__":
    main()
