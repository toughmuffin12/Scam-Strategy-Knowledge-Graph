import json
from pathlib import Path
from jsonschema import Draft202012Validator
from sskg_construction.schema_io import provider_strict_schema

def test_const_only_schema_is_compiled_with_equivalent_explicit_type(tmp_path):
    source={"type":"object","additionalProperties":False,"required":["marker"],"properties":{"marker":{"const":"__PROGRAM_ASSIGNED__"}}}
    path=tmp_path/'schema.json';path.write_text(json.dumps(source),encoding='utf-8')
    compiled=provider_strict_schema(tmp_path,'schema.json')
    marker=compiled['properties']['marker']
    assert marker=={'const':'__PROGRAM_ASSIGNED__','type':'string'}
    for value in ({'marker':'__PROGRAM_ASSIGNED__'},{'marker':'other'}):
        assert Draft202012Validator(source).is_valid(value)==Draft202012Validator(compiled).is_valid(value)

def test_refinement_provider_schema_has_types_on_all_const_nodes():
    root=Path(__file__).resolve().parents[1]
    schema=provider_strict_schema(root/'schemas','refinement_response.schema.json')
    def visit(node):
        if isinstance(node,dict):
            if 'const' in node: assert 'type' in node
            for value in node.values():visit(value)
        elif isinstance(node,list):
            for value in node:visit(value)
    visit(schema)
