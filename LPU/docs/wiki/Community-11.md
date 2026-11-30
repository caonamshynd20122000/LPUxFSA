# Community-11
*68 nodes*

## Key Nodes
- **llm_ref.py** (degree 16) — `sw/ref/llm_ref.py`
- **math.cc** (degree 14) — `tests/cocotb/math.cc`
- **main()** (degree 8) — `sw/ref/llm_ref.py`
- **TinyGPT** (degree 7) — `sw/ref/llm_ref.py`
- **secded_golden.py** (degree 7) — `lpu_test_utils/secded_golden.py`
- **AttentionBlock** (degree 5) — `sw/ref/llm_ref.py`
- **FFNBlock** (degree 5) — `sw/ref/llm_ref.py`
- **TransformerLayer** (degree 5) — `sw/ref/llm_ref.py`
- **.__init__()** (degree 5) — `sw/ref/llm_ref.py`
- **secded_inv_64_57_enc()** (degree 5) — `lpu_test_utils/secded_golden.py`
- **.__init__()** (degree 4) — `sw/ref/llm_ref.py`
- **_parity()** (degree 4) — `lpu_test_utils/secded_golden.py`
- **secded_inv_39_32_enc()** (degree 4) — `lpu_test_utils/secded_golden.py`
- **run_partial_mobilenet.cc** (degree 4) — `tests/cocotb/tutorial/tfmicro/run_partial_mobilenet.cc`
- **gelu()** (degree 3) — `sw/ref/llm_ref.py`

## Connections from top node: llm_ref.py
- `imports` [EXTRACTED] → **math.cc** ([[Community-11]]) @ `sw/ref/llm_ref.py`
- `contains` [EXTRACTED] → **layer_norm()** ([[Community-11]]) @ `sw/ref/llm_ref.py`
- `contains` [EXTRACTED] → **gelu()** ([[Community-11]]) @ `sw/ref/llm_ref.py`
- `contains` [EXTRACTED] → **stable_softmax()** ([[Community-11]]) @ `sw/ref/llm_ref.py`
- `contains` [EXTRACTED] → **causal_mask()** ([[Community-11]]) @ `sw/ref/llm_ref.py`
- `contains` [EXTRACTED] → **AttentionBlock** ([[Community-11]]) @ `sw/ref/llm_ref.py`
- `contains` [EXTRACTED] → **FFNBlock** ([[Community-11]]) @ `sw/ref/llm_ref.py`
- `contains` [EXTRACTED] → **TransformerLayer** ([[Community-11]]) @ `sw/ref/llm_ref.py`
- `contains` [EXTRACTED] → **TinyGPT** ([[Community-11]]) @ `sw/ref/llm_ref.py`
- `contains` [EXTRACTED] → **from_pretrained()** ([[Community-11]]) @ `sw/ref/llm_ref.py`
