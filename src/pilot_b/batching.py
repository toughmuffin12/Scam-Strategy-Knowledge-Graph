from __future__ import annotations
import json
try:
 import tiktoken
 ENC=tiktoken.get_encoding('o200k_base')
except Exception: ENC=None

def token_count(text):
    return len(ENC.encode(text)) if ENC else max(1,(len(text)+2)//3)

def pack_token_batches(items, token_budget, render=lambda x:json.dumps(x,ensure_ascii=False,separators=(',',':')), fixed_overhead=0):
    batches=[]; current=[]; used=fixed_overhead
    for item in items:
        cost=token_count(render(item))+1
        if current and used+cost>token_budget:
            batches.append(current); current=[]; used=fixed_overhead
        if fixed_overhead+cost>token_budget: raise ValueError('single_item_exceeds_token_budget')
        current.append(item); used+=cost
    if current:batches.append(current)
    return batches
