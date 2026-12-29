"""Schema-constrained generation for an in-process Transformers model.

This is the ZeroGPU Space's stand-in for Ollama's `format` parameter: the
sampler can only pick tokens that keep the output a valid instance of the
target JSON schema, so malformed output stays impossible rather than
unlikely (the guarantee app/llm.py is built on).

It uses lm-format-enforcer's core (TokenEnforcer) directly instead of its
`integrations.transformers` module, because that module imports a path that
Transformers 5 removed, and Gradio 6 (which ZeroGPU's gr.Server needs) needs a
huggingface_hub that Transformers 4 refuses. The tokenizer-table code below
is a copy of that module's, so behavior matches it.
"""

import functools
import json

from lmformatenforcer import JsonSchemaParser, TokenEnforcer, TokenEnforcerTokenizerData


def build_tokenizer_data(tokenizer) -> TokenEnforcerTokenizerData:
    """One-off table of every regular token's text. Slow on a ~150k vocab
    (it decodes each token), so build it once at startup and reuse it."""
    vocab_size = len(tokenizer)
    token_0 = tokenizer.encode("0")[-1]
    special = set(tokenizer.all_special_ids)
    regular_tokens = []
    for token_idx in range(vocab_size):
        if token_idx in special:
            continue
        # Prepend token "0" and drop its character, so a leading space on a
        # word-start token survives decoding.
        decoded_after_0 = tokenizer.decode([token_0, token_idx])[1:]
        decoded_regular = tokenizer.decode([token_idx])
        regular_tokens.append((token_idx, decoded_after_0, len(decoded_after_0) > len(decoded_regular)))

    def decode(tokens):
        return tokenizer.decode(tokens).rstrip("\ufffd")

    return TokenEnforcerTokenizerData(regular_tokens, decode, tokenizer.eos_token_id, False, vocab_size)


class OutputCutOff(RuntimeError):
    """Generation hit max_new_tokens before the JSON was complete."""


def generate_json(model, tokenizer, tokenizer_data, messages: list[dict], schema: dict,
                  *, max_new_tokens: int = 768, temperature: float = 0.1) -> str:
    """Run one chat completion constrained to `schema` and return the JSON text."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    enforcer = TokenEnforcer(tokenizer_data, JsonSchemaParser(schema))

    def allowed(_batch_id, sent):
        return enforcer.get_allowed_tokens(sent.tolist()).allowed_tokens

    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=temperature if temperature > 0 else None,
        top_p=None,
        top_k=None,
        prefix_allowed_tokens_fn=allowed,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    try:
        json.loads(text)
    except json.JSONDecodeError as exc:
        raise OutputCutOff(f"teacher output stopped after {len(new_tokens)} tokens, before the JSON closed") from exc
    return text
