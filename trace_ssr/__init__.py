"""Standalone TRACE integration for Self-Synthesized Rehearsal."""

MODELS = {
    "llama31": ("meta-llama/Llama-3.1-8B", "llama"),
    "gemma2": ("google/gemma-2-9b", "gemma2"),
}
ENCODER = "princeton-nlp/sup-simcse-roberta-base"
REVISIONS = {
    MODELS["llama31"][0]: "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
    MODELS["gemma2"][0]: "33c193028431c2fde6c6e51f29e6f17b60cbfac6",
    ENCODER: "4bf73c6b5df517f74188c5e9ec159b2208c89c08",
}
