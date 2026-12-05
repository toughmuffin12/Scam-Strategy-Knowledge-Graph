"""Single authoritative schema request construction and strict response normalization."""
from __future__ import annotations
import json, re
from pathlib import Path
from typing import Any

SCHEMA_START='BEGIN AUTHORITATIVE INITIAL RESPONSE JSON SCHEMA'
SCHEMA_END='END AUTHORITATIVE INITIAL RESPONSE JSON SCHEMA'
EXAMPLE_START='BEGIN FORMAT-ONLY EXAMPLE JSON'
EXAMPLE_END='END FORMAT-ONLY EXAMPLE JSON'
CONFLICTING_PROMPT_PATTERNS=(r'return\s+(?:a\s+)?(?:list|sequence)\s+of\s+tuples', r'legacy\s+tuples?', r'python[- ]style\s+tuples?', r'output\s+tuples?\s+instead')

class RequestContractError(ValueError): pass
class ResponseFormatError(ValueError): pass

def load_schema(path: Path) -> dict[str,Any]:
    schema=json.loads(path.read_text(encoding='utf-8-sig'))
    import jsonschema
    if not isinstance(schema,dict): raise RequestContractError('authoritative_schema_missing_or_incomplete')
    jsonschema.Draft202012Validator.check_schema(schema)
    return schema

def make_unrelated_example() -> dict[str,Any]:
    return {'entities':[{'local_id':'n1','label':'vendor','entity_type':'Actor','description':'A vendor in a formatting example.','evidence':{'quote':'a vendor'}}],
      'events':[{'local_id':'e1','label':'emailed vendor','entity_type':'Event','description':'A customer emailed a vendor.','actor_or_speaker':'customer','assertion_source':'customer','assertion_mode':'reported','status':'performed','speech_act_kind':'statement','evidence':{'quote':'emailed a vendor'}}],
      'relations':[{'source_id':'e1','target_id':'n1','relation_type':'CONTACTS','description':'The email is directed to the vendor.','evidence':{'quote':'emailed a vendor'}}]}

def build_request(narrative:str, base_prompt:str, schema:dict[str,Any], *, model:str, max_tokens:int,
                  stage:str='initial', registry_context:dict[str,Any]|None=None) -> dict[str,Any]:
    import jsonschema
    if not isinstance(schema,dict): raise RequestContractError('authoritative_schema_missing_or_incomplete')
    jsonschema.Draft202012Validator.check_schema(schema)
    for pattern in CONFLICTING_PROMPT_PATTERNS:
        if re.search(pattern,base_prompt,re.IGNORECASE): raise RequestContractError('conflicting_legacy_output_instruction')
    if not isinstance(schema,dict) or not schema.get('$defs') or not schema.get('properties'):
        raise RequestContractError('authoritative_schema_missing_or_incomplete')
    rendered=base_prompt.replace('{{narrative}}',narrative)
    if '{{narrative}}' in rendered: raise RequestContractError('narrative_placeholder_unexpanded')
    # One schema object is loaded from the validator's own file and embedded verbatim as JSON value.
    schema_text=json.dumps(schema,ensure_ascii=False,sort_keys=True,separators=(',',':'))
    example=make_unrelated_example()
    jsonschema.Draft202012Validator(schema).validate(example)
    example_text=json.dumps(example,ensure_ascii=False,sort_keys=True,separators=(',',':'))
    addition=(f'\n\n{SCHEMA_START}\n{schema_text}\n{SCHEMA_END}'
      f'\n\n{EXAMPLE_START}\n{example_text}\n{EXAMPLE_END}'
      '\nThe example is unrelated and demonstrates format only; never copy its facts. '
      'Return exactly one JSON object matching the authoritative schema. Do not add Markdown fences or commentary. '
      'If any earlier instruction conflicts with this schema, this schema and the ID ownership rules govern.')
    if stage=='gleaning':
        if registry_context is None: raise RequestContractError('gleaning_requires_registry_context')
        rendered=rendered.replace('{{registry_context}}',json.dumps(registry_context,ensure_ascii=False,sort_keys=True))
        if '{{registry_context}}' in rendered: raise RequestContractError('registry_context_placeholder_unexpanded')
        # Gleaning schema is supplied by caller; existing IDs must be limited by visible context.
        addition += '\nOnly reference existing stable IDs printed in the registry context.'
    system=rendered+addition
    return {'model':model,'messages':[{'role':'system','content':system},{'role':'user','content':'Extract only from the report narrative shown in the system message. Return the schema object only.'}],'max_tokens':max_tokens}

def serialized_request_bytes(body:dict[str,Any], validator_schema:dict[str,Any]) -> bytes:
    import jsonschema
    raw=json.dumps(body,ensure_ascii=False,separators=(',',':')).encode('utf-8')
    roundtrip=json.loads(raw)
    system=roundtrip['messages'][0]['content']
    if system.count(SCHEMA_START)!=1 or system.count(SCHEMA_END)!=1: raise RequestContractError('schema_instruction_missing_or_duplicated')
    encoded=system.split(SCHEMA_START,1)[1].split(SCHEMA_END,1)[0].strip()
    visible_schema=json.loads(encoded)
    if visible_schema!=validator_schema: raise RequestContractError('request_schema_differs_from_validator')
    if system.count(EXAMPLE_START)!=1 or system.count(EXAMPLE_END)!=1: raise RequestContractError('format_example_missing_or_duplicated')
    example=json.loads(system.split(EXAMPLE_START,1)[1].split(EXAMPLE_END,1)[0].strip())
    jsonschema.Draft202012Validator(validator_schema).validate(example)
    return raw

def normalize_model_content(content:str)->tuple[str,str]:
    """Accept bare JSON, or remove exactly one outer ```json fence losslessly."""
    if not isinstance(content,str): raise ResponseFormatError('assistant_content_not_text')
    stripped=content.strip()
    if stripped.startswith('```'):
        match=re.fullmatch(r'```json[ \t]*\r?\n([\s\S]*?)\r?\n```',stripped,flags=re.IGNORECASE)
        if not match: raise ResponseFormatError('unsupported_or_malformed_markdown_fence')
        inner=match.group(1)
        if inner.lstrip().startswith('```') or inner.rstrip().endswith('```'):
            raise ResponseFormatError('multiple_or_nested_markdown_fences')
        return inner,'remove_single_outer_json_fence'
    return content,'none'

def parse_model_content(content:str)->tuple[dict[str,Any],dict[str,str]]:
    normalized,action=normalize_model_content(content)
    try: payload=json.loads(normalized)
    except json.JSONDecodeError as exc: raise ResponseFormatError(f'invalid_json:{exc.msg}') from exc
    if not isinstance(payload,dict): raise ResponseFormatError('top_level_json_not_object')
    return payload,{'normalization':action,'raw_content_sha256':__import__('hashlib').sha256(content.encode('utf-8')).hexdigest(),'normalized_content_sha256':__import__('hashlib').sha256(normalized.encode('utf-8')).hexdigest()}
