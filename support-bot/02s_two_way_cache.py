# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Run uv run support-bot/02s_two_way_cache.py. Two worker roles on one GPU."""
import argparse
from io import BytesIO

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# KNOBS TO BREAK IT: --reverse changes the first reply. --edit invalidates the prefix.
LIMIT = 64


def encode(tok, messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok.encode(text, add_special_tokens=False)


def pick(model, cache, ids):
    if not ids:
        raise ValueError("Need at least one new token to score the next one.")
    return mx.argmax(model(mx.array([ids]), cache=cache)[0, -1]).item()


def finish(model, tok, cache, token):
    # The final stop token is picked but never fed through this worker.
    reply = []
    while token not in tok.eos_token_ids:
        if len(reply) == LIMIT:
            raise RuntimeError("Reply limit reached")
        reply.append(token)
        token = pick(model, cache, [token])
    return reply, token


def send(src, dst, start):
    """Serialize only the missing positions. Both sides already share the prefix."""
    end = src[0].offset
    if not 0 <= start < end or len(src) != len(dst):
        raise ValueError("Bad transfer range or layer count")
    packet, data = BytesIO(), {}
    for i, layer in enumerate(src):
        if layer.offset != end or dst[i].offset != start:
            raise ValueError("Cache positions do not line up")
        k, v = layer.keys_and_values()
        data[f"k{i}"], data[f"v{i}"] = k[:, :, start:end], v[:, :, start:end]
    mx.save_safetensors(packet, data)
    size = packet.tell()
    packet.seek(0)
    received = mx.load(packet, format="safetensors")
    for i, target in enumerate(dst):
        target.update_and_fetch(received[f"k{i}"], received[f"v{i}"])
    checks = [mx.array_equal(x, y) for a, b in zip(src, dst, strict=True)
              for x, y in zip(a.keys_and_values(), b.keys_and_values(), strict=True)]
    if not mx.all(mx.stack(checks)).item():
        raise RuntimeError("The receiver's cache differs from the sender's.")
    print(f"  Positions {start+1} to {end} ({end-start} tokens, {size:,} bytes)")


def replay(model, tok, ids, prefix, saved, label):
    # Reuse only a complete token-for-token match in this small demo.
    valid = ids[:len(prefix)] == prefix and len(prefix) < len(ids)
    used = len(prefix) if valid else 0
    cache = make_prompt_cache(model)
    if used:
        for dst, src in zip(cache, saved, strict=True):
            if src.offset != used:
                raise ValueError("Wrong cache length")
            k, v = src.keys_and_values()
            dst.state = k, v, used
    first = pick(model, cache, ids[used:])
    reply, stop = finish(model, tok, cache, first)
    print(f"{label}: reused {used}, processed {len(ids)-used} -> {tok.decode(reply)!r}")
    return (reply, stop), used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--edit", action="store_true")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    model, tok = load(MODEL)
    order = "CAP-741 then CAP-714" if args.reverse else "CAP-714 then CAP-741"
    messages = [
        dict(role="system", content="Hat shop catalog. CAP-741 is green. CAP-714 is red."),
        dict(role="user", content=f"List the two caps and their colors in this order: {order}. "
             "Use one short sentence."),
    ]
    prompt = encode(tok, messages)
    prefill, decode = make_prompt_cache(model), make_prompt_cache(model)
    first = pick(model, prefill, prompt)
    print(f"Prefill picked {tok.decode([first])!r}. Sending prompt KV to decode.")
    send(prefill, decode, 0)
    reply, stop = finish(model, tok, decode, first)
    answer = tok.decode(reply)
    print("Turn one:", answer)
    if not reply or stop not in tok.eos_token_ids:
        raise RuntimeError("Expected a nonempty answer and a stop token.")
    if args.edit:
        messages[0]["content"] = "Updated " + messages[0]["content"]
    messages.extend([
        dict(role="assistant", content=answer),
        dict(role="user", content="Which color did you mention first in your reply? "
             "Reply with just the lowercase color."),
    ])
    ids = encode(tok, messages)
    history = prompt + reply
    if not args.edit and ids[:len(history)+1] != history + [stop]:
        raise RuntimeError("The chat template changed the earlier token sequence.")
    print(f"Turn two: {len(ids)} prompt tokens, including chat markers.")
    baseline, _ = replay(model, tok, ids, [], [], "From scratch")
    one_way, old = replay(model, tok, ids, prompt, prefill, "One way")
    if ids[:len(history)] == history:
        print("Decode sends only the reply KV back to prefill.")
        send(decode, prefill, len(prompt))
    else:
        print("Earlier text changed. Skip the transfer and rebuild.")
    both, new = replay(model, tok, ids, history, prefill, "Two way")
    if baseline != one_way or baseline != both:
        raise RuntimeError("Reply token IDs or stop decisions changed.")
    expected = "green" if args.reverse else "red"
    if tok.decode(baseline[0]).strip() != expected:
        raise RuntimeError("The model did not identify the expected color.")
    assert (old, new) == ((0, 0) if args.edit else (len(prompt), len(history)))
    print(f"Same reply and stop. Return transfer saved {new-old} prefill positions.")


if __name__ == "__main__":
    main()
