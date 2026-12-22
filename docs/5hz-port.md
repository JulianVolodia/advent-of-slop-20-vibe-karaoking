# Port of the ACE-Step 5Hz language model to the browser

Gate (passed): the official Python path with the 5Hz LM (`thinking=True`, 30 s, CPU) writes a clip with sung words.
Reference: `acestep/core/generation/handler/audio_codes.py` and `acestep/llm_inference.py`.

## Stages

1. **Hints graph (done in scratchpad).** Codes `[1, N, 1]` (int64, 5 Hz) to hints `[1, 5N, 64]` (25 Hz), exported to
   ONNX (`gate/onnx/hints_5hz_to_25hz.onnx`, 422 MB). Max abs difference to PyTorch 8e-6.
2. **LM step in the browser.** The decoder step is already exported (`lm5hz_step_int8.onnx`). Port the generation loop:
   KV cache, sampling (temperature, top-k, top-p), stop on the end token.
3. **Constrained decoding.** The official LM writes a short metadata block first, then the codes. The logits processor
   keeps the output in valid form (`constrained_logits_processor.py`).
4. **DiT context.** Replace the silence context with the hints from stage 1 when the LM ran.
5. **Check.** Same seed and lyrics in the browser and in Python; listen; Whisper on the words.

## Open questions

- Does the browser run need the metadata block, or can the metadata come from the form (BPM, key, duration)?
- Which LM export is used: the int8 step at 2.3 GB, or a smaller variant?
