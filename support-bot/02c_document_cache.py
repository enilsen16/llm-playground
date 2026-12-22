# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx-lm==0.32.2"]
# ///
"""Scaled-down local reproduction of Fireworks' selective document KV-cache reuse.

Run on Apple silicon from llm-playground/:
    uv run support-bot/02c_document_cache.py
    uv run support-bot/02c_document_cache.py --trace-return

Compares three prefill paths on fictional Pinewhistle Pennants shop documents:
  1. full   : full causal prefill over [prefix, doc_0, ..., doc_5, question]
  2. splice : join independently cached documents (RoPE-shifted to joined offsets)
  3. repair : probe question attention, then genuinely recompute selected later-doc
              positions across all layers with preceding context, leaving all other
              cached KV rows untouched.

Inspired by https://fireworks.ai/research/reusing-document-kv-caches
Our six documents have 445 to 1,161 tokens each. We keep the 16-token block
size and 5% attention budget, and reduce the boundary from 128 to 32 tokens.
X1 and X5 have extra clues in the notes, so the second set is a mix of
multi-fact questions. It does not isolate cross-document reasoning.
"""

import argparse
from statistics import median
from time import perf_counter

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import KVCache, make_prompt_cache

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# KNOBS TO BREAK IT: try --boundary 0 --attn-pct 0 (collapses to plain splice),
# or --boundary 0 --attn-pct 5 (attention only), or --attn-pct 20.
BLOCK_SIZE = 16
BOUNDARY_TOKENS = 32  # Two blocks per later document for this small demo.
ATTN_PCT = 5.0        # Fireworks uses 5% of all later-document rows in 16-tok blocks.
REPEATS = 5
MAX_NEW_TOKENS = 16

SYSTEM_INTRO = (
    "You are the internal support assistant for Pinewhistle Pennants, a fictional "
    "neighborhood sports-pennant shop. Answer strictly from the shop documents below. "
    "Apply any later policy addenda or support escalation overrides when relevant. "
    "Reply with ONLY the short answer (a single number, code, name, or word) and no extra text."
)


def build_shop_documents():
    """Six fictional Pinewhistle Pennants documents (~550-650 tokens each)."""
    doc0 = """Document 0: Store Operations, Hubs & Loyalty Policy (Effective September)
Pinewhistle Pennants operates three regional fulfillment hubs across the coast:
- Hub code HUB-NORTH is located in the city of Cedarport (north pier annex, bay 1 through bay 6).
- Hub code HUB-WEST is located in the city of Alderbay (harbor industrial park, dock 2).
- Hub code HUB-EAST is located in the city of Birchhaven (old mill depot, loading gate 4).

Standard shipping and handling rules:
- Standard ground shipping costs $7 for orders under $65 and is free at $65 or more.
- Rush two-day air processing adds a flat $12 fee regardless of order subtotal.
- Gift wrapping with a printed pennant sleeve adds a flat $4 fee per order.
- Oversized stadium banners incur an $18 rigid-tube handling fee and ship via ground only.
- Wholesale bulk cartons over 25 pounds require pallet pickup approval from the depot manager.

Loyalty program discount tiers (applied to merchandise subtotal before shipping):
- Copper tier members receive a 5% discount on eligible shop merchandise.
- Silver tier members receive a 10% discount on eligible shop merchandise.
- Gold tier members receive a 15% discount on eligible shop merchandise.
- Founder pass holders receive free gift wrapping and priority seam-inspection before dispatch.

Standard return windows measured from carrier delivery date:
- Unworn jerseys may be returned within 21 days of delivery with original neck tags attached.
- Stitched felt pennants may be returned within 30 days of delivery in flat, uncreased condition.
- Wool caps and knit scarves may be returned within 14 days of delivery if unworn.
- Enamel pins, ceramic mugs, and canvas totes may be returned within 28 days of delivery.
- Custom embroidered banners with personalized initials are final sale and non-returnable.

Quality inspection & packaging standards:
- Every felt pennant ships flat between twin corrugated backing boards to prevent tip curl.
- All stitched jerseys undergo a 4-point hem check before bagging in breathable tissue paper.
- Support desk operating hours are Monday through Saturday, 8:30 AM to 6:00 PM local harbor time.
- Inventory cycle counts occur every Sunday evening at 9:00 PM across all three regional hubs.
- Damaged-in-transit claims must include two clear box photos within 7 days of delivery.
- Exchange shipments automatically reuse the original hub unless that SKU is on regional hold.
- Backordered accessories ship separately at no extra postage once replenished at their home hub.
- Store credit vouchers remain valid for 365 days from issue date and cannot be redeemed for cash.
- Telephone orders are no longer accepted; all adjustments must be logged with an order ID."""

    catalog_rows = [
        ("CAP-701", "Harbor Canvas Cap", "cap", "navy", 22, "HUB-NORTH", "180g"),
        ("CAP-705", "Pier Twill Cap", "cap", "sand", 24, "HUB-WEST", "190g"),
        ("CAP-709", "Dockyard Mesh Cap", "cap", "charcoal", 21, "HUB-EAST", "165g"),
        ("CAP-714", "Signal Wool Cap", "cap", "crimson", 28, "HUB-EAST", "210g"),
        ("CAP-718", "Tidewater Corduroy Cap", "cap", "forest", 26, "HUB-NORTH", "205g"),
        ("PEN-301", "Mini Desk Pennant", "pennant", "amber", 16, "HUB-WEST", "95g"),
        ("PEN-304", "Classic Locker Pennant", "pennant", "ivory", 25, "HUB-EAST", "140g"),
        ("PEN-308", "Stitched Harbor Pennant", "pennant", "cobalt", 34, "HUB-NORTH", "160g"),
        ("PEN-312", "Vintage Felt Championship Pennant", "pennant", "burgundy", 39, "HUB-WEST", "175g"),
        ("PEN-315", "Twin-Stripe Wall Pennant", "pennant", "ochre", 31, "HUB-EAST", "155g"),
        ("JRS-502", "Practice Mesh Jersey", "jersey", "heather", 58, "HUB-NORTH", "340g"),
        ("JRS-506", "Home Flannel Jersey", "jersey", "cream", 84, "HUB-EAST", "460g"),
        ("JRS-512", "Striped Away Jersey", "jersey", "slate", 78, "HUB-WEST", "420g"),
        ("JRS-517", "Throwback Club Jersey", "jersey", "maroon", 92, "HUB-NORTH", "475g"),
        ("SCF-211", "Ribbed Bleacher Scarf", "scarf", "mustard", 22, "HUB-EAST", "230g"),
        ("SCF-215", "Fringed Ferry Scarf", "scarf", "pewter", 26, "HUB-WEST", "245g"),
        ("SCF-219", "Moss Knit Scarf", "scarf", "moss", 24, "HUB-NORTH", "235g"),
        ("SCF-224", "Lighthouse Check Scarf", "scarf", "rust", 29, "HUB-EAST", "255g"),
        ("MUG-103", "Enamel Campfire Mug", "mug", "speckled", 18, "HUB-WEST", "310g"),
        ("MUG-108", "Stoneware Dugout Mug", "mug", "clay", 20, "HUB-NORTH", "390g"),
        ("TOT-604", "Heavy Duck Gear Tote", "tote", "natural", 32, "HUB-EAST", "410g"),
        ("TOT-609", "Waxed Bleacher Tote", "tote", "olive", 38, "HUB-WEST", "440g"),
        ("PIN-802", "Brass Whistle Lapel Pin", "pin", "brass", 11, "HUB-NORTH", "35g"),
        ("PIN-807", "Crossed Oars Enamel Pin", "pin", "teal", 12, "HUB-EAST", "40g"),
    ]
    doc1 = (
        "Document 1: Autumn Catalog & SKU Reference (Season A4)\n"
        "Each catalog entry lists SKU, item title, category, default color, unit price in USD, "
        "assigned fulfillment hub code, and packed shipping weight:\n"
        + "\n".join(
            f"- {sku} | {name} | category: {cat} | color: {col} | price: ${price} | hub: {hub} | weight: {wt}"
            for sku, name, cat, col, price, hub, wt in catalog_rows
        )
        + "\nCatalog notes: All Autumn A4 stock passed colorfastness testing in August. "
        "Items listed under category 'pennant' use 14-ounce pressed wool felt with sewn spine tabs. "
        "Items under category 'jersey' follow unisex chest sizing from XS through 3XL. "
        "Replacement stock for seasonal colors is scheduled for late November replenishment."
    )

    orders = [
        ("PP-401", "Dara Lin", "Copper", "CAP-701", 2, "standard", "no", "delivered"),
        ("PP-402", "Bram Novak", "Silver", "MUG-103", 1, "standard", "no", "delivered"),
        ("PP-403", "Tessa Cho", "Copper", "PEN-301", 3, "standard", "yes", "in transit"),
        ("PP-404", "Gavin Bell", "Gold", "TOT-604", 1, "rush", "no", "delivered"),
        ("PP-405", "Hana Okafor", "Silver", "CAP-705", 2, "standard", "no", "packed"),
        ("PP-406", "Ilan Perry", "Copper", "JRS-502", 1, "standard", "no", "in transit"),
        ("PP-407", "Keiko Sato", "Silver", "SCF-211", 2, "standard", "yes", "delivered"),
        ("PP-408", "Maren Solis", "Gold", "PEN-308", 2, "standard", "no", "in transit"),
        ("PP-409", "Lukas Reed", "Copper", "PIN-802", 4, "standard", "no", "delivered"),
        ("PP-410", "Priya Nair", "Silver", "PEN-304", 1, "rush", "no", "packed"),
        ("PP-411", "Soren Hall", "Copper", "MUG-108", 2, "standard", "no", "delivered"),
        ("PP-412", "Elena Ruiz", "Gold", "JRS-506", 1, "standard", "yes", "in transit"),
        ("PP-413", "Noel Grant", "Copper", "CAP-709", 1, "standard", "no", "delivered"),
        ("PP-414", "Tomas Lind", "Silver", "CAP-714", 1, "rush", "no", "held"),
        ("PP-415", "Amina Yusuf", "Copper", "TOT-609", 1, "standard", "no", "in transit"),
        ("PP-416", "Caleb Moss", "Silver", "PEN-312", 1, "standard", "no", "delivered"),
        ("PP-417", "Freya Holm", "Gold", "SCF-215", 2, "standard", "yes", "packed"),
        ("PP-418", "Devon Cruz", "Copper", "PIN-807", 3, "standard", "no", "delivered"),
        ("PP-419", "Nadia Kemp", "Copper", "JRS-512", 1, "standard", "yes", "held"),
        ("PP-420", "Rory Walsh", "Silver", "CAP-718", 2, "standard", "no", "in transit"),
        ("PP-421", "Sadia Malik", "Gold", "JRS-517", 1, "rush", "no", "packed"),
        ("PP-422", "Jonah Beck", "Copper", "PEN-315", 2, "standard", "no", "delivered"),
        ("PP-423", "Owen Pike", "Gold", "SCF-219", 3, "standard", "no", "in transit"),
        ("PP-424", "Clara Voss", "Silver", "SCF-224", 1, "standard", "no", "delivered"),
    ]
    doc2 = (
        "Document 2: Customer Order Ledger — October Batch (Orders PP-401 to PP-424)\n"
        "Summary of active and recent October customer orders recorded at checkout:\n"
        + "\n".join(
            f"- Order {oid} | customer: {cust} | loyalty: {tier} | SKU: {sku} | qty: {qty} | "
            f"shipping: {ship} | gift_wrap: {wrap} | status: {st}"
            for oid, cust, tier, sku, qty, ship, wrap, st in orders
        )
        + "\nLedger audit note: Orders marked 'held' await support review or stock verification "
        "before handoff to the regional carrier. Loyalty tier discounts are recorded at checkout "
        "based on the customer's active tier at order placement."
    )

    doc3 = """Document 3: Warehouse Dispatch & Carrier Bulletin (October Operations)
Regional carrier assignments are keyed strictly by hub city name:
- Dispatches departing from Cedarport are handed exclusively to carrier FjordPost.
  FjordPost uses tracking prefix FJ, departs daily at 4:30 PM, and averages 3 business days ground.
- Dispatches departing from Alderbay are handed exclusively to carrier Redwing Freight.
  Redwing Freight uses tracking prefix RW, departs daily at 5:15 PM, and averages 4 business days ground.
- Dispatches departing from Birchhaven are handed exclusively to carrier TideLine.
  TideLine uses tracking prefix TL, departs daily at 3:45 PM, and averages 2 business days ground.

Parcel sorting, carton codes, and dock advisories:
- Carton code BX-FLAT is reserved for stitched felt pennants up to 30 inches long.
- Carton code BX-CUBE is used for stoneware mugs, campfire mugs, and stacked cap packs.
- Carton code BX-SOFT is a moisture-resistant poly mailer used for scarves and jerseys.
- Express two-day air parcels must clear label scanning 90 minutes before the daily carrier departure.
- Cedarport bay 3 is undergoing door-seal maintenance on Thursday mornings; bays 1, 2, and 4 remain active.
- Alderbay dock 2 installed a new conveyor scale on October 4, cutting parcel weigh-in time by 18 percent.
- Birchhaven gate 4 experienced a brief coastal fog delay on October 9; all backlog cleared by October 11.
- Carrier claims for missing scans require the two-letter tracking prefix plus the 6-digit manifest number.
- Saturday afternoon pickups are suspended for Redwing Freight during October; Friday late parcels roll to Monday.
- FjordPost requires dry-ink thermal labels on BX-FLAT sleeves to avoid smudging in coastal rain.
- TideLine offers automated SMS arrival notices when the recipient phone field is present on the manifest.
- Regional transfer vans between Birchhaven and Cedarport run every Wednesday at 6:00 AM for stock rebalancing.
- Palletized bulk shipments over 25 pounds bypass daily parcel vans and book separate dock appointments.
- Any package returned to sender as undeliverable is routed back to the originating hub city for restocking."""

    doc4 = """Document 4: Seasonal Policy Addenda & October Exceptions
The following temporary amendments apply to all orders placed during the October batch and
supersede earlier September baseline rules where explicitly stated:

1. October Pennant Return Extension:
   Because many customers purchase felt pennants in October for November homecoming weekends,
   the return window for all items in category 'pennant' is extended from 30 days to 45 days
   from delivery for October orders. Jerseys remain at 21 days and caps/scarves remain at 14 days.

2. Coastal Storm Shipping Waiver (Birchhaven Only):
   For October shipments originating from Birchhaven, the free standard shipping minimum is
   temporarily lowered from $65 to $45 to offset minor fog delays. Cedarport and Alderbay
   keep the standard $65 threshold.

3. Gold Tier Rush Processing Waiver:
   Gold tier members placing rush two-day air orders in October pay $0 rush processing instead
   of the standard $12 rush fee. Copper and Silver tier members still pay the $12 rush fee.

4. Holiday Gift-Wrap Packaging Notice:
   During October, gift-wrapped orders include a cedar-scented tissue insert at no additional charge;
   the base gift-wrap fee remains $4 for non-Founder customers.

5. Multi-Unit Scarf Bundle Rule:
   Ordering 3 or more scarves of the same SKU in a single October order qualifies for a complimentary
   enamel pin pack (not redeemable as cash or price reduction; unit prices remain unchanged).

6. Exchange & Restocking Guidance:
   No restocking fee applies to standard-condition returns received within the applicable window.
   Returned custom banners sent back without prior authorization will be held for 14 days at the
   receiving hub before donation. Promo codes cannot be stacked with loyalty tier discounts unless
   the support escalation desk explicitly attaches a single-use courtesy voucher to the order record.
   Inventory holds triggered by dye-lot variances automatically pause carrier handoff until the
   escalation team confirms customer approval for the updated colorway."""

    doc5 = """Document 5: Support Escalation & Fulfillment Notes (October Log)
Active agent notes attached to specific October orders and batch inspections:

- Note #01 (Order PP-403): Customer requested flat-pack verification for three mini pennants;
  confirmed BX-FLAT packing before Alderbay handoff. No action required.
- Note #02 (Order PP-405): Duplicate address line cleaned up prior to label print at Alderbay.
- Note #03 (Order PP-406): Customer asked about sizing chart for Practice Mesh Jersey; sent PDF guide.
- Note #04 (Batch Check — MUG-103): Two chipped rims found in crate 4B at Alderbay; swapped before dispatch.
- Note #05 (Order PP-410): Rush label printed at 2:00 PM at Birchhaven; made the 3:45 PM TideLine truck.
- Note #06 (Order PP-412): Gift note updated to read "Happy Homecoming!" before sealing parcel.
- Note #07 (Dye-Lot Substitution — SKU JRS-512): The initial October dye batch of Striped Away Jersey
  (SKU JRS-512) arrived off-spec in slate. Warehouse QA replaced all held October JRS-512 units with
  the approved replacement color teal. Any held October order containing JRS-512 now ships in teal.
- Note #08 (Order PP-414): Held at Birchhaven due to fog-delay rush miss. Support issued courtesy
  voucher code AUTUMN-92 to Tomas Lind and rescheduled rush pickup for the next morning window.
- Note #09 (Order PP-416): Delivery photo confirmed on covered front porch; customer thanked agent.
- Note #10 (Order PP-417): Founder gift-wrap check requested; customer is Gold, not Founder, so $4 fee kept.
- Note #11 (Order PP-419): Held pending dye-lot QA on JRS-512; Nadia Kemp approved the Note #07 color
  substitution so the parcel can release on the next Redwing Freight pickup.
- Note #12 (Order PP-420): Customer asked to change shipping speed after dispatch; parcel already scanned.
- Note #13 (Order PP-421): Verified Gold tier rush waiver applied cleanly ($0 rush fee charged).
- Note #14 (Order PP-423): Owen Pike confirmed three scarves qualify for the complimentary pin pack.
- Note #15 (Inventory Audit): Birchhaven stock of CAP-714 dropped to 12 units; reorder scheduled."""

    return [
        ("Store Operations, Hubs & Loyalty Policy", doc0),
        ("Autumn Catalog & SKU Reference", doc1),
        ("Customer Order Ledger — October Batch", doc2),
        ("Warehouse Dispatch & Carrier Bulletin", doc3),
        ("Seasonal Policy Addenda & Exceptions", doc4),
        ("Support Escalation & Fulfillment Notes", doc5),
    ]


# Twelve fixed evaluation questions (6 direct lookups + 6 multi-fact questions).
QUESTIONS = [
    # --- Simple single-document lookups (one from each document 0..5) ---
    ("L1", "lookup", "What is the standard gift-wrap fee in dollars? Reply with the number only.", "4"),
    ("L2", "lookup", "What is the unit price in dollars of SKU PEN-308? Reply with the number only.", "34"),
    ("L3", "lookup", "Which SKU was ordered in order PP-419? Reply with the SKU code only.", "JRS-512"),
    ("L4", "lookup", "What two-letter tracking prefix does carrier Redwing Freight use? Reply with the prefix only.", "RW"),
    ("L5", "lookup", "Under the October policy addendum, how many days is the extended return window for pennants? Reply with the number only.", "45"),
    ("L6", "lookup", "What courtesy voucher code was issued for order PP-414? Reply with the code only.", "AUTUMN-92"),
    # --- Multi-fact questions (some have redundant evidence in the notes) ---
    ("X1", "multi-fact", "Which hub city ships SKU CAP-714? Reply with the city name only.", "Birchhaven"),
    ("X2", "multi-fact", "What is the unit price in dollars of the item ordered in order PP-423? Reply with the number only.", "24"),
    ("X3", "multi-fact", "What loyalty discount percentage applies to order PP-408? Reply with the number and % sign only.", "15%"),
    ("X4", "multi-fact", "Which carrier ships SKU PEN-308? Reply with the carrier name only.", "FjordPost"),
    ("X5", "multi-fact", "After the October dye-lot substitution, what color is shipping for order PP-419? Reply with the color word only.", "teal"),
    ("X6", "multi-fact", "Under the October policy addendum, how many days does the customer for order PP-408 have to return their item? Reply with the number only.", "45"),
]


def encode_parts(tokenizer, docs):
    """Tokenize prefix and each document independently so cached & full token IDs match 1:1."""
    prefix_text = f"<|im_start|>system\n{SYSTEM_INTRO}\n\n"
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    doc_ids = [
        tokenizer.encode(f"=== {title} ===\n{body}\n\n", add_special_tokens=False)
        for title, body in docs
    ]
    return prefix_ids, doc_ids


def encode_question(tokenizer, question):
    text = f"<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    return tokenizer.encode(text, add_special_tokens=False)


def normalize_answer(text):
    cleaned = text.strip().splitlines()[0].strip() if text.strip() else ""
    return cleaned.strip(" .\"'`$").casefold()


def is_exact_match(pred, expected):
    return normalize_answer(pred) == normalize_answer(expected)


def precompute_rope_tables(model, positions):
    """Precompute float32 cos/sin for arbitrary (possibly non-contiguous) absolute positions."""
    rope = model.model.layers[0].self_attn.rope
    inv_freq = 1.0 / (rope.base ** (mx.arange(0, rope.dims, 2, dtype=mx.float32) / rope.dims))
    angles = positions.astype(mx.float32)[:, None] * (rope.scale * inv_freq[None, :])
    return mx.cos(angles)[None, None, :, :], mx.sin(angles)[None, None, :, :]


def apply_rope_positions(x, cos, sin):
    """Apply non-traditional RoPE at explicit per-token positions in float32, matching mx.fast.rope."""
    half = x.shape[-1] // 2
    xf = x.astype(mx.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(x.dtype)


def build_prefix_cache(model, prefix_ids):
    """Prefill shared prefix once; returns list of (k_rot, v) per layer."""
    mx.synchronize()
    start = perf_counter()
    cache = make_prompt_cache(model)
    model.model(mx.array([prefix_ids]), cache=cache)
    p = len(prefix_ids)
    kv = [(layer.keys[..., :p, :], layer.values[..., :p, :]) for layer in cache]
    mx.eval(kv)
    mx.synchronize()
    return kv, (perf_counter() - start) * 1000


def build_document_cache(model, doc_ids, prefix_kv):
    """Prefill one document seeing ONLY shared prefix and itself.

    Stores pre-RoPE keys (k_pre) and values (v) so the document can later be placed at
    any joined offset with a single exact mx.fast.rope(..., offset=doc_start) call.
    """
    mx.synchronize()
    start = perf_counter()
    p = prefix_kv[0][0].shape[2]
    n = len(doc_ids)
    h = model.model.embed_tokens(mx.array([doc_ids]))
    doc_kv = []
    for layer, (kp, vp) in zip(model.model.layers, prefix_kv, strict=True):
        attn = layer.self_attn
        xn = layer.input_layernorm(h)
        q = attn.q_proj(xn).reshape(1, n, attn.n_heads, -1).transpose(0, 2, 1, 3)
        k_pre = attn.k_proj(xn).reshape(1, n, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = attn.v_proj(xn).reshape(1, n, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q_rot = attn.rope(q, offset=p)
        k_rot = attn.rope(k_pre, offset=p)
        k_full = mx.concatenate([kp, k_rot], axis=2)
        v_full = mx.concatenate([vp, v], axis=2)
        out = mx.fast.scaled_dot_product_attention(q_rot, k_full, v_full, scale=attn.scale, mask="causal")
        out = out.transpose(0, 2, 1, 3).reshape(1, n, -1)
        h = h + attn.o_proj(out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        doc_kv.append((k_pre, v))
    mx.eval(doc_kv)
    mx.synchronize()
    return doc_kv, (perf_counter() - start) * 1000


def splice_document_caches(model, prefix_kv, doc_kvs):
    """Join prefix + independently built document caches with exact joined RoPE offsets."""
    p = prefix_kv[0][0].shape[2]
    starts = []
    cur = p
    for dkv in doc_kvs:
        starts.append(cur)
        cur += dkv[0][0].shape[2]
    spliced = []
    for li, layer in enumerate(model.model.layers):
        rope = layer.self_attn.rope
        ks = [prefix_kv[li][0]] + [rope(dkv[li][0], offset=st) for dkv, st in zip(doc_kvs, starts, strict=True)]
        vs = [prefix_kv[li][1]] + [dkv[li][1] for dkv in doc_kvs]
        spliced.append((mx.concatenate(ks, axis=2), mx.concatenate(vs, axis=2)))
    return spliced, starts, cur


def kv_list_to_prompt_cache(kv_list):
    """Wrap a list of (k, v) tensors into standard mlx_lm KVCaches for decoding."""
    caches = []
    for k, v in kv_list:
        c = KVCache()
        c.state = k, v, k.shape[2]
        caches.append(c)
    return caches


def greedy_decode(model, tokenizer, first_token, cache, stops, max_new=MAX_NEW_TOKENS):
    """Continue greedy decoding from first_token using the produced KV cache."""
    tokens = []
    tok = first_token
    for _ in range(max_new):
        if tok in stops:
            break
        tokens.append(tok)
        piece = tokenizer.decode([tok])
        if "\n" in piece and len(tokens) > 1:
            break
        hidden = model.model(mx.array([[tok]]), cache=cache)
        logits = model.lm_head(hidden[:, -1:, :])[0, 0]
        tok = mx.argmax(logits).item()
    return tokenizer.decode(tokens).strip()


def run_full_prefill(model, full_ids):
    """Mode 1: full causal prefill over prefix + all documents + question."""
    mx.synchronize()
    t0 = perf_counter()
    cache = make_prompt_cache(model)
    hidden = model.model(mx.array([full_ids]), cache=cache)
    logits = model.lm_head(hidden[:, -1:, :])[0, 0].astype(mx.float32)
    first_tok = mx.argmax(logits).item()
    mx.synchronize()
    ms = (perf_counter() - t0) * 1000
    return first_tok, logits, cache, ms


def run_plain_splice(model, prefix_kv, doc_kvs, q_ids):
    """Mode 2: splice independent caches with RoPE alignment, then process question only."""
    mx.synchronize()
    t0 = perf_counter()
    spliced, _, n_ctx = splice_document_caches(model, prefix_kv, doc_kvs)
    cache = kv_list_to_prompt_cache(spliced)
    hidden = model.model(mx.array([q_ids]), cache=cache)
    logits = model.lm_head(hidden[:, -1:, :])[0, 0].astype(mx.float32)
    first_tok = mx.argmax(logits).item()
    mx.synchronize()
    ms = (perf_counter() - t0) * 1000
    return first_tok, logits, cache, ms


def probe_question_attention(model, spliced, q_ids):
    """Step 1 of selective repair: run question on spliced cache & sum attention per doc token."""
    n_ctx = spliced[0][0].shape[2]
    q_len = len(q_ids)
    h = model.model.embed_tokens(mx.array([q_ids]))
    attn_scores = mx.zeros((n_ctx,), dtype=mx.float32)
    q_pos = n_ctx + mx.arange(q_len, dtype=mx.int32)
    k_pos = mx.arange(n_ctx + q_len, dtype=mx.int32)
    add_mask = mx.where(k_pos[None, :] <= q_pos[:, None], mx.array(0.0, dtype=mx.float32), mx.array(-mx.inf, dtype=mx.float32))
    for li, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        xn = layer.input_layernorm(h)
        q = attn.q_proj(xn).reshape(1, q_len, attn.n_heads, -1).transpose(0, 2, 1, 3)
        k = attn.k_proj(xn).reshape(1, q_len, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = attn.v_proj(xn).reshape(1, q_len, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q = attn.rope(q, offset=n_ctx)
        k = attn.rope(k, offset=n_ctx)
        ks, vs = spliced[li]
        ka = mx.concatenate([ks, k], axis=2)
        va = mx.concatenate([vs, v], axis=2)
        n_rep = attn.n_heads // attn.n_kv_heads
        qg = q.reshape(1, attn.n_kv_heads, n_rep, q_len, -1).astype(mx.float32)
        kg = ka[:, :, None, :, :].astype(mx.float32)
        vg = va[:, :, None, :, :]
        # Compute scores in float32 to avoid fp16 overflow on Qwen2.5 outlier heads.
        scores = mx.matmul(qg, kg.swapaxes(-1, -2)) * attn.scale
        weights = mx.softmax(scores + add_mask, axis=-1)
        attn_scores = attn_scores + weights[..., :n_ctx].sum(axis=(0, 1, 2, 3))
        out = mx.matmul(weights.astype(va.dtype), vg).reshape(1, attn.n_heads, q_len, -1)
        out = out.transpose(0, 2, 1, 3).reshape(1, q_len, -1)
        h = h + attn.o_proj(out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    mx.eval(attn_scores)
    return attn_scores


def select_repair_positions(attn_scores, doc_starts, doc_lengths, boundary_tokens, attn_pct, block_size=BLOCK_SIZE):
    """Step 2: Boundary tokens of each later doc + top-attention 16-token blocks."""
    scores_list = attn_scores.tolist()
    later_rows = sum(doc_lengths[1:])
    boundary_pos = []
    candidates = []  # (mean_attn, doc_idx, start_pos, end_pos)

    for doc_idx in range(1, len(doc_starts)):
        d_start = doc_starts[doc_idx]
        d_end = d_start + doc_lengths[doc_idx]
        b_end = min(d_start + boundary_tokens, d_end)
        boundary_pos.extend(range(d_start, b_end))
        for b_start in range(b_end, d_end, block_size):
            blk_end = min(b_start + block_size, d_end)
            mean_score = sum(scores_list[b_start:blk_end]) / (blk_end - b_start)
            candidates.append((mean_score, doc_idx, b_start, blk_end))

    n_attn_blocks = int(later_rows * (attn_pct / 100.0)) // block_size
    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen_blocks = candidates[:n_attn_blocks]

    attn_pos = []
    for _, _, b_start, blk_end in chosen_blocks:
        attn_pos.extend(range(b_start, blk_end))

    selected = sorted(set(boundary_pos) | set(attn_pos))
    info = {
        "later_rows": later_rows,
        "boundary_rows": len(boundary_pos),
        "attn_rows": len(attn_pos),
        "attn_blocks": len(chosen_blocks),
        "total_selected": len(selected),
        "chosen_blocks": chosen_blocks,
    }
    return selected, info


def recompute_selected_and_query(model, all_doc_ids, q_ids, spliced, selected_positions):
    """Step 3: genuinely recompute ONLY selected_positions across all layers + final query.

    Every selected position p attends causally to all positions <= p (using freshly
    recomputed KV for earlier selected positions and cached spliced KV for unselected
    positions). Question tokens sit at N_ctx..N_ctx+Q-1 and attend to the repaired cache.
    Because mask is key_pos <= query_pos and every p < N_ctx, question tokens never leak
    into any document position.
    """
    n_ctx = len(all_doc_ids)
    q_len = len(q_ids)
    m = len(selected_positions)
    run_pos = selected_positions + list(range(n_ctx, n_ctx + q_len))
    run_ids = [all_doc_ids[p] for p in selected_positions] + q_ids
    r = m + q_len

    pos_arr = mx.array(run_pos, dtype=mx.int32)
    sel_arr = mx.array(selected_positions, dtype=mx.int32) if m > 0 else None
    cos, sin = precompute_rope_tables(model, pos_arr)
    causal_bool = mx.arange(n_ctx + q_len, dtype=mx.int32)[None, :] <= pos_arr[:, None]
    causal_mask = mx.where(causal_bool, mx.array(0.0, dtype=mx.float16), mx.array(-mx.inf, dtype=mx.float16))

    h = model.model.embed_tokens(mx.array([run_ids]))
    repaired_kv = []
    for li, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        xn = layer.input_layernorm(h)
        q = attn.q_proj(xn).reshape(1, r, attn.n_heads, -1).transpose(0, 2, 1, 3)
        k = attn.k_proj(xn).reshape(1, r, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = attn.v_proj(xn).reshape(1, r, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q = apply_rope_positions(q, cos, sin)
        k = apply_rope_positions(k, cos, sin)

        # Build a fresh KV tensor for this layer; spliced[li] is never mutated.
        ks, vs = spliced[li]
        k_layer = mx.concatenate([ks, k[:, :, m:, :]], axis=2)
        v_layer = mx.concatenate([vs, v[:, :, m:, :]], axis=2)
        if m > 0:
            k_layer[:, :, sel_arr, :] = k[:, :, :m, :]
            v_layer[:, :, sel_arr, :] = v[:, :, :m, :]

        out = mx.fast.scaled_dot_product_attention(q, k_layer, v_layer, scale=attn.scale, mask=causal_mask)
        out = out.transpose(0, 2, 1, 3).reshape(1, r, -1)
        h = h + attn.o_proj(out)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        repaired_kv.append((k_layer, v_layer))

    h = model.model.norm(h)
    logits = model.lm_head(h[:, -1:, :])[0, 0].astype(mx.float32)
    first_tok = mx.argmax(logits).item()
    return first_tok, logits, repaired_kv


def run_selective_repair(model, prefix_kv, doc_kvs, all_doc_ids, doc_lengths, q_ids, boundary_tokens, attn_pct):
    """Mode 3: end-to-end splice -> probe -> select -> selective repair + final query."""
    mx.synchronize()
    t0 = perf_counter()

    spliced, doc_starts, _ = splice_document_caches(model, prefix_kv, doc_kvs)
    mx.eval(spliced)
    mx.synchronize()
    t_splice = perf_counter()

    attn_scores = probe_question_attention(model, spliced, q_ids)
    mx.synchronize()
    t_probe = perf_counter()

    selected, info = select_repair_positions(attn_scores, doc_starts, doc_lengths, boundary_tokens, attn_pct)
    t_select = perf_counter()

    first_tok, logits, repaired_kv = recompute_selected_and_query(model, all_doc_ids, q_ids, spliced, selected)
    mx.synchronize()
    t_repair = perf_counter()

    phases = {
        "splice": (t_splice - t0) * 1000,
        "probe": (t_probe - t_splice) * 1000,
        "select": (t_select - t_probe) * 1000,
        "repair_q": (t_repair - t_select) * 1000,
        "total": (t_repair - t0) * 1000,
    }
    return first_tok, logits, kv_list_to_prompt_cache(repaired_kv), phases, info


def verify_correctness(model, tokenizer, prefix_kv, doc_kvs, prefix_ids, doc_ids, all_doc_ids):
    """Run strict numerical and causal correctness checks against full prefill."""
    print("\n=== Verification Checks ===")
    q_ids = encode_question(tokenizer, QUESTIONS[9][2])  # X4: multi-hop carrier question
    full_ids = all_doc_ids + q_ids
    n_ctx = len(all_doc_ids)
    d0_end = len(prefix_ids) + len(doc_ids[0])

    # Snapshot original saved caches to prove zero mutation / state carryover later.
    prefix_snap = [(mx.array(k), mx.array(v)) for k, v in prefix_kv]
    doc_snaps = [[(mx.array(k), mx.array(v)) for k, v in dkv] for dkv in doc_kvs]
    mx.eval(prefix_snap, doc_snaps)

    # Full prefill reference
    full_tok, full_logits, full_cache, _ = run_full_prefill(model, full_ids)
    spliced, doc_starts, _ = splice_document_caches(model, prefix_kv, doc_kvs)
    mx.eval(spliced)

    # Check 1: prefix + doc_0 in spliced cache matches full prefill within fp16 ULP (~0.25 at |K|~420).
    d0_k_diff = max(
        mx.max(mx.abs(spliced[li][0][..., :d0_end, :] - full_cache[li].keys[..., :d0_end, :])).item()
        for li in range(len(spliced))
    )
    max_k_mag = max(mx.max(mx.abs(full_cache[li].keys[..., :d0_end, :])).item() for li in range(len(spliced)))
    assert d0_k_diff <= 0.5, f"doc_0 K diff too large: {d0_k_diff}"
    print(f"[PASS] 1. Prefix + doc_0 exactness vs full prefill: max |dK| = {d0_k_diff:.4f} (max |K| = {max_k_mag:.1f}, fp16 ULP ~0.25)")

    # Check 2: All-rows repair (recomputing every later-doc row) matches full prefill.
    all_later = list(range(d0_end, n_ctx))
    all_tok, all_logits, all_kv = recompute_selected_and_query(model, all_doc_ids, q_ids, spliced, all_later)
    all_logit_diff = mx.max(mx.abs(all_logits - full_logits)).item()
    all_k_diff = max(
        mx.max(mx.abs(all_kv[li][0][..., : len(full_ids), :] - full_cache[li].keys[..., : len(full_ids), :])).item()
        for li in range(len(all_kv))
    )
    all_k_mag = max(mx.max(mx.abs(full_cache[li].keys[..., : len(full_ids), :])).item() for li in range(len(all_kv)))
    assert all_tok == full_tok and all_logit_diff < 0.25, f"All-rows repair mismatch: tok {all_tok} vs {full_tok}, diff {all_logit_diff}"
    print(
        f"[PASS] 2. All-rows repair == full prefill: same top-1 token ({tokenizer.decode([all_tok])!r}), "
        f"max |dLogit| = {all_logit_diff:.4f}, max |dK| = {all_k_diff:.4f} ({100.0 * all_k_diff / all_k_mag:.2f}% of max |K|)"
    )

    # Check 3: No future leakage (mutating doc_5 does not change doc_1..doc_4 KV; mutating question does not change doc KV).
    d5_start = doc_starts[-1]
    subset = sorted(
        list(range(doc_starts[1], doc_starts[1] + 32))
        + list(range(doc_starts[3], doc_starts[3] + 32))
        + list(range(d5_start, d5_start + 32))
    )
    _, _, rep_base = recompute_selected_and_query(model, all_doc_ids, q_ids, spliced, subset)
    mut_doc_ids = list(all_doc_ids)
    mut_doc_ids[d5_start + 5] = (mut_doc_ids[d5_start + 5] + 137) % 50000
    _, _, rep_mut_doc = recompute_selected_and_query(model, mut_doc_ids, q_ids, spliced, subset)
    leak_doc = max(
        mx.max(mx.abs(rep_mut_doc[li][0][..., :d5_start, :] - rep_base[li][0][..., :d5_start, :])).item()
        for li in range(len(rep_base))
    )
    mut_q = [(t + 73) % 50000 for t in q_ids]
    _, _, rep_mut_q = recompute_selected_and_query(model, all_doc_ids, mut_q, spliced, subset)
    leak_q = max(
        mx.max(mx.abs(rep_mut_q[li][0][..., :n_ctx, :] - rep_base[li][0][..., :n_ctx, :])).item()
        for li in range(len(rep_base))
    )
    assert leak_doc == 0.0 and leak_q == 0.0, f"Future leakage detected: doc={leak_doc}, q={leak_q}"
    print(f"[PASS] 3. No future leakage: doc5->doc1..4 max |dK| = {leak_doc:.1f}, question->docs max |dK| = {leak_q:.1f}")

    # Check 4: Fused repair+query equals separate repair pass followed by standard question pass.
    _, _, rep_only_kv = recompute_selected_and_query(model, all_doc_ids, [], spliced, subset)
    sep_cache = kv_list_to_prompt_cache([(k[..., :n_ctx, :], v[..., :n_ctx, :]) for k, v in rep_only_kv])
    sep_hidden = model.model(mx.array([q_ids]), cache=sep_cache)
    sep_logits = model.lm_head(sep_hidden[:, -1:, :])[0, 0].astype(mx.float32)
    fused_tok, fused_logits, _ = recompute_selected_and_query(model, all_doc_ids, q_ids, spliced, subset)
    fused_diff = mx.max(mx.abs(fused_logits - sep_logits)).item()
    assert fused_tok == mx.argmax(sep_logits).item() and fused_diff < 0.15, f"Fused vs separate diff {fused_diff}"
    print(f"[PASS] 4. Fused repair+query == separate repair then query: max |dLogit| = {fused_diff:.4f}")

    # Check 5: Unselected later-doc positions remain strictly untouched while selected ones update.
    sel_set = set(subset)
    unsel_idx = mx.array([p for p in range(d0_end, n_ctx) if p not in sel_set], dtype=mx.int32)
    sel_idx = mx.array(subset, dtype=mx.int32)
    unsel_diff = max(
        mx.max(mx.abs(rep_base[li][0][:, :, unsel_idx, :] - spliced[li][0][:, :, unsel_idx, :])).item()
        for li in range(len(spliced))
    )
    sel_diff = max(
        mx.max(mx.abs(rep_base[li][0][:, :, sel_idx, :] - spliced[li][0][:, :, sel_idx, :])).item()
        for li in range(len(spliced))
    )
    assert unsel_diff == 0.0 and sel_diff > 1.0, f"Selective update failed: unsel={unsel_diff}, sel={sel_diff}"
    print(f"[PASS] 5. Selective mutation: unselected later rows max |dK| = {unsel_diff:.1f}, selected rows max |dK| = {sel_diff:.2f}")

    # Check 6: Original saved prefix_kv and doc_kvs are bit-for-bit untouched (no state carryover).
    pref_carry = max(
        mx.max(mx.abs(prefix_kv[li][0] - prefix_snap[li][0])).item()
        + mx.max(mx.abs(prefix_kv[li][1] - prefix_snap[li][1])).item()
        for li in range(len(prefix_kv))
    )
    doc_carry = max(
        mx.max(mx.abs(dkv[li][0] - snap[li][0])).item() + mx.max(mx.abs(dkv[li][1] - snap[li][1])).item()
        for dkv, snap in zip(doc_kvs, doc_snaps, strict=True)
        for li in range(len(dkv))
    )
    assert pref_carry == 0.0 and doc_carry == 0.0, f"State carryover detected: {pref_carry}, {doc_carry}"
    print(f"[PASS] 6. Zero state carryover on saved prefix/doc caches: max diff = {max(pref_carry, doc_carry):.1f}")

    # Check 7: Spliced later-doc keys honor joined RoPE offsets (shifted from offset=P to doc_start[d]).
    rope0 = model.model.layers[0].self_attn.rope
    p_len = len(prefix_ids)
    d1_s, d1_e = doc_starts[1], doc_starts[1] + len(doc_ids[1])
    k_expected_rot = rope0(doc_kvs[1][0][0], offset=d1_s)
    k_unshifted = rope0(doc_kvs[1][0][0], offset=p_len)
    rot_err = mx.max(mx.abs(spliced[0][0][..., d1_s:d1_e, :] - k_expected_rot)).item()
    shift_delta = mx.max(mx.abs(spliced[0][0][..., d1_s:d1_e, :] - k_unshifted)).item()
    assert rot_err == 0.0 and shift_delta > 1.0, f"RoPE offset check failed: err={rot_err}, shift={shift_delta}"
    print(f"[PASS] 7. Joined RoPE offset alignment (doc_1 at pos {d1_s} vs unshifted {p_len}): err = {rot_err:.1f}, shift |dK| = {shift_delta:.2f}")


def show_attention_evidence(tokenizer, all_doc_ids, doc_starts, title_by_doc, qid, question, info, top_k=5):
    """Display the top attention-selected 16-token passages for inspection."""
    print(f"\nAttention-selected passages for {qid} ({question}):")
    for rank, (score, doc_idx, b_start, b_end) in enumerate(info["chosen_blocks"][:top_k], start=1):
        snippet = tokenizer.decode(all_doc_ids[b_start:b_end]).replace("\n", "\\n")
        rel_start = b_start - doc_starts[doc_idx]
        rel_end = b_end - doc_starts[doc_idx]
        print(
            f"  #{rank} Doc {doc_idx} ({title_by_doc[doc_idx][:26]:26s}) "
            f"tok {rel_start:3d}-{rel_end:3d} | attn={score:6.2f} | {snippet!r}"
        )


def trace_return(model, tokenizer, prefix_kv, doc_kvs, ids, lengths, boundary, pct):
    """Keep the question and documents fixed. Change only which KV rows get rebuilt."""
    qid, _, question, expected = next(q for q in QUESTIONS if q[0] == "X6")
    query = encode_question(tokenizer, question)
    stops = set(tokenizer.eos_token_ids)
    joined, starts, n_ctx = splice_document_caches(model, prefix_kv, doc_kvs)
    assert n_ctx == len(ids)
    scores = probe_question_attention(model, joined, query)
    selected, info = select_repair_positions(scores, starts, lengths, boundary, pct)
    blocks = info["chosen_blocks"]
    show_attention_evidence(tokenizer, ids, starts, [title for title, _ in build_shop_documents()],
                            qid, question, info, top_k=len(blocks))
    print("Rank by average attention per token, summed over layers, heads and query positions.")
    print(f"Selected {info['boundary_rows']} opening positions + {info['attn_rows']} by attention"
          f" = {len(selected)} of {info['later_rows']} later positions.")
    print("Every trial starts with the same saved KV. No passage is deleted or replaced.")
    print(f"Expected answer: {expected} days. P({expected[0]}) is the chance of starting with that digit.")
    digit = tokenizer.encode(expected[0], add_special_tokens=False)
    assert len(digit) == 1

    def trial(label, positions):
        first, logits, kv = recompute_selected_and_query(model, ids, query, joined, sorted(positions))
        answer = greedy_decode(model, tokenizer, first, kv_list_to_prompt_cache(kv), stops)
        probability = mx.softmax(logits)[digit[0]].item()
        print(f"{label:24} {len(positions):4} rows | P({expected[0]}) {probability:8.3%} | answer {answer!r}")
        return answer

    picked = set(selected)
    by_attention = {pos for _, _, start, end in blocks for pos in range(start, end)}
    trial("No recomputation", [])
    trial("Openings only", picked - by_attention)
    trial("Attention blocks only", by_attention)
    baseline = trial("All selected positions", picked)
    # Freeze the ranking. Leaving a block out does not promote another block.
    changed = []
    for rank, (_, _, start, end) in enumerate(blocks, 1):
        answer = trial(f"All except block #{rank}", picked.difference(range(start, end)))
        if answer != baseline:
            changed.append((rank, start, end))
    for rank, (_, _, start, end) in enumerate(blocks, 1):
        trial(f"Only block #{rank}", range(start, end))
    if len(changed) > 1:
        print("Exploratory follow-up using the blocks whose omission changed the answer:",
              [rank for rank, _, _ in changed])
        together = {p for _, start, end in changed for p in range(start, end)}
        trial("Only those blocks", together)
        trial("All except those blocks", picked - together)


def benchmark_speed(model, prefix_kv, doc_kvs, all_doc_ids, doc_lengths, q_ids, boundary_tokens, attn_pct, repeats):
    """Synchronized warm TTFT benchmark with alternating mode order."""
    full_ids = all_doc_ids + q_ids
    modes = ("full", "splice", "repair")
    times = {m: [] for m in modes}
    phase_runs = {"splice": [], "probe": [], "select": [], "repair_q": [], "total": []}
    last_info = None

    for trial in range(repeats + 1):  # trial 0 is warm-up
        order = modes if trial % 2 == 0 else tuple(reversed(modes))
        for mode in order:
            if mode == "full":
                _, _, _, ms = run_full_prefill(model, full_ids)
            elif mode == "splice":
                _, _, _, ms = run_plain_splice(model, prefix_kv, doc_kvs, q_ids)
            else:
                _, _, _, phases, last_info = run_selective_repair(
                    model, prefix_kv, doc_kvs, all_doc_ids, doc_lengths, q_ids, boundary_tokens, attn_pct
                )
                ms = phases["total"]
                if trial > 0:
                    for k, v in phases.items():
                        phase_runs[k].append(v)
            if trial > 0:
                times[mode].append(ms)

    return times, phase_runs, last_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-return", action="store_true", help="trace X6 and test individual repair blocks")
    parser.add_argument("--boundary", type=int, default=BOUNDARY_TOKENS, help="boundary tokens per later doc")
    parser.add_argument("--attn-pct", type=float, default=ATTN_PCT, help="extra attention budget (% of later doc rows)")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="timed trials per mode after 1 warm-up")
    args = parser.parse_args()
    if args.boundary < 0 or not 0 <= args.attn_pct <= 100 or args.repeats < 1:
        parser.error("Use a nonnegative boundary, an attention percentage from 0 to 100 and at least one repeat.")

    model, tokenizer = load(MODEL)
    stops = set(tokenizer.eos_token_ids)
    docs = build_shop_documents()
    prefix_ids, doc_ids = encode_parts(tokenizer, docs)
    doc_lengths = [len(d) for d in doc_ids]
    all_doc_ids = prefix_ids + [t for d in doc_ids for t in d]
    doc_starts = []
    cur = len(prefix_ids)
    for length in doc_lengths:
        doc_starts.append(cur)
        cur += length
    later_rows = sum(doc_lengths[1:])

    print(f"{MODEL} on {mx.default_device()}.")
    print(
        f"Context: prefix {len(prefix_ids)} tok + {len(docs)} docs {doc_lengths} = "
        f"{len(all_doc_ids)} tokens before the question ({later_rows} later-doc rows)."
    )
    print(
        f"Rule: Boundary {args.boundary} tok/later-doc + Attention {args.attn_pct:.1f}% "
        f"in {BLOCK_SIZE}-tok blocks (scaled from Fireworks' Boundary 128 + Attention 5%)."
    )

    # Warm up Metal shaders with a tiny dummy pass so prefix build timing isn't skewed by JIT compile.
    _warm = model.model(mx.array([prefix_ids[:4]]))
    mx.eval(_warm)
    mx.synchronize()

    # --- Offline cache build (reported separately from per-request TTFT) ---
    prefix_kv, prefix_ms = build_prefix_cache(model, prefix_ids)
    doc_kvs = []
    doc_build_ms = []
    for ids in doc_ids:
        dkv, ms = build_document_cache(model, ids, prefix_kv)
        doc_kvs.append(dkv)
        doc_build_ms.append(ms)
    total_kv_bytes = sum(t.nbytes for pair in prefix_kv for t in pair) + sum(
        t.nbytes for dkv in doc_kvs for pair in dkv for t in pair
    )
    print(
        f"\nOffline cache build (one-time per document): prefix {prefix_ms:.1f} ms + "
        f"docs {[round(m, 1) for m in doc_build_ms]} ms = {prefix_ms + sum(doc_build_ms):.1f} ms total "
        f"({total_kv_bytes / 2**20:.1f} MiB KV)."
    )

    if args.trace_return:
        trace_return(model, tokenizer, prefix_kv, doc_kvs, all_doc_ids, doc_lengths,
                     args.boundary, args.attn_pct)
        return

    # --- Correctness checks ---
    verify_correctness(model, tokenizer, prefix_kv, doc_kvs, prefix_ids, doc_ids, all_doc_ids)

    # --- Accuracy evaluation across all 12 fixed questions ---
    print("\n=== Accuracy Comparison (12 Fixed Questions: 6 Lookup, 6 Multi-Fact) ===")
    header = f"{'ID':3s} {'Type':9s} {'Target':12s} | {'Full':14s} | {'Splice':14s} | {'Repair':14s} | Repaired"
    print(header)
    print("-" * len(header))

    counts = {
        mode: {"lookup": 0, "multi-fact": 0, "total": 0}
        for mode in ("full", "splice", "repair")
    }
    saved_evidence = {}

    for qid, qtype, question, expected in QUESTIONS:
        q_ids = encode_question(tokenizer, question)
        full_ids = all_doc_ids + q_ids

        f_tok, _, f_cache, _ = run_full_prefill(model, full_ids)
        f_ans = greedy_decode(model, tokenizer, f_tok, f_cache, stops)

        s_tok, _, s_cache, _ = run_plain_splice(model, prefix_kv, doc_kvs, q_ids)
        s_ans = greedy_decode(model, tokenizer, s_tok, s_cache, stops)

        r_tok, _, r_cache, _, info = run_selective_repair(
            model, prefix_kv, doc_kvs, all_doc_ids, doc_lengths, q_ids, args.boundary, args.attn_pct
        )
        r_ans = greedy_decode(model, tokenizer, r_tok, r_cache, stops)

        for mode, ans in (("full", f_ans), ("splice", s_ans), ("repair", r_ans)):
            ok = is_exact_match(ans, expected)
            counts[mode][qtype] += int(ok)
            counts[mode]["total"] += int(ok)

        f_mark = "ok" if is_exact_match(f_ans, expected) else "X "
        s_mark = "ok" if is_exact_match(s_ans, expected) else "X "
        r_mark = "ok" if is_exact_match(r_ans, expected) else "X "
        rep_pct = 100.0 * info["total_selected"] / later_rows
        print(
            f"{qid:3s} {qtype:9s} {expected:12s} | "
            f"{f_mark} {f_ans[:11]:11s} | {s_mark} {s_ans[:11]:11s} | {r_mark} {r_ans[:11]:11s} | "
            f"{info['total_selected']}/{later_rows} ({rep_pct:.1f}%)"
        )
        saved_evidence[qid] = (question, info, f_ans, s_ans, r_ans, expected)

    print("\nAccuracy summary:")
    for mode, label in (("full", "Full prefill"), ("splice", "Plain splice"), ("repair", "Selective repair")):
        c = counts[mode]
        print(
            f"  {label:17s}: Lookup {c['lookup']}/6, Multi-fact {c['multi-fact']}/6, "
            f"Overall {c['total']}/12 ({100.0 * c['total'] / 12:.1f}%)"
        )

    # --- Attention pattern evidence ---
    print("\n=== Attention Pattern Evidence (Probe Top 16-Token Blocks) ===")
    title_by_doc = [title for title, _ in docs]
    # Inspect a lookup hit (L6), a multi-fact hit (X5), every case where splice & repair disagreed,
    # and any case where repair missed a full-prefill hit so both wins and misses are visible.
    inspect_ids = ["L6", "X5"]
    for qid, (_, _, f_ans, s_ans, r_ans, exp) in saved_evidence.items():
        if is_exact_match(s_ans, exp) != is_exact_match(r_ans, exp) and qid not in inspect_ids:
            inspect_ids.append(qid)
    for qid, (_, _, f_ans, s_ans, r_ans, exp) in saved_evidence.items():
        if is_exact_match(f_ans, exp) and not is_exact_match(r_ans, exp) and qid not in inspect_ids:
            inspect_ids.append(qid)
    for qid in inspect_ids:
        question, info, _, _, _, _ = saved_evidence[qid]
        show_attention_evidence(tokenizer, all_doc_ids, doc_starts, title_by_doc, qid, question, info)

    # --- Synchronized warm speed benchmark ---
    bench_qid, _, bench_q, _ = QUESTIONS[9]  # X4: cross-document carrier question
    bench_q_ids = encode_question(tokenizer, bench_q)
    print(f"\n=== Warm Synchronized TTFT Benchmark ({bench_qid}, 1 warm-up + {args.repeats} alternating trials) ===")
    times, phase_runs, info = benchmark_speed(
        model, prefix_kv, doc_kvs, all_doc_ids, doc_lengths, bench_q_ids, args.boundary, args.attn_pct, args.repeats
    )
    n_q = len(bench_q_ids)
    n_full = len(all_doc_ids) + n_q
    n_rep = info["total_selected"]
    print(
        f"Rows processed per request: full={n_full}, splice={n_q}, "
        f"repair={n_q} (probe) + {n_rep} (repaired: {info['boundary_rows']} boundary + "
        f"{info['attn_rows']} attn in {info['attn_blocks']} blocks) + {n_q} (final Q) = {n_rep + 2 * n_q}"
    )
    full_med = median(times["full"])
    for mode, label in (("full", "Full prefill"), ("splice", "Plain splice"), ("repair", "Selective repair")):
        med = median(times[mode])
        speedup = full_med / med
        print(f"  {label:17s}: median {med:7.2f} ms ({speedup:5.2f}x vs full) | trials {[round(t, 2) for t in times[mode]]}")
    print(
        "  Repair phase medians (ms): "
        + ", ".join(f"{k}={median(v):.2f}" for k, v in phase_runs.items())
    )


if __name__ == "__main__":
    main()
