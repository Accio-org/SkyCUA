def generation_finish_reason(tokenizer, ids):
    if len(ids):
        last = int(ids[-1])
        if last == getattr(tokenizer, "eos_token_id", None) or tokenizer.decode(
                [last], skip_special_tokens=False) in ("<|im_end|>", "<|endoftext|>"):
            return "eos"
    return "length_truncated"
