"""Load versioned local JSON Schemas without network resolution."""
from __future__ import annotations
import json
import copy
from pathlib import Path
from jsonschema import Draft202012Validator


class ProviderSchemaError(ValueError):
    pass


def bundle_schema(schema_dir: Path, filename: str) -> dict:
    """Inline local file and fragment references for deterministic offline use."""
    schema_dir = Path(schema_dir).resolve()
    root = json.loads((schema_dir / filename).read_text(encoding="utf-8"))
    def resolve(node, current_doc, current_path, stack):
        if isinstance(node, dict) and "$ref" in node:
            ref = node["$ref"]
            file_part, _, fragment = ref.partition("#")
            target_path = (current_path.parent / file_part).resolve() if file_part else current_path
            target_doc = json.loads(target_path.read_text(encoding="utf-8")) if target_path != current_path else current_doc
            target = target_doc
            if fragment:
                for part in fragment.lstrip("/").split("/"):
                    target = target[part.replace("~1", "/").replace("~0", "~")]
            key = (str(target_path), fragment)
            if key in stack:
                return copy.deepcopy(target)
            expanded = resolve(copy.deepcopy(target), target_doc, target_path, stack | {key})
            siblings = {k: resolve(v, current_doc, current_path, stack) for k, v in node.items() if k != "$ref"}
            if siblings and isinstance(expanded, dict):
                expanded.update(siblings)
            return expanded
        if isinstance(node, dict): return {k: resolve(v, current_doc, current_path, stack) for k, v in node.items()}
        if isinstance(node, list): return [resolve(v, current_doc, current_path, stack) for v in node]
        return node
    return resolve(root, root, (schema_dir / filename).resolve(), set())


def validator_for(schema_dir: Path, filename: str) -> Draft202012Validator:
    return Draft202012Validator(bundle_schema(schema_dir, filename))


def provider_strict_schema(schema_dir: Path, filename: str) -> dict:
    """Compile the authoritative internal schema into strict Structured Outputs form.

    Optional properties become required nullable fields. Objects are closed recursively.
    An unconstrained schema is rejected instead of being sent as an unsupported provider
    construct. The compiler is deterministic; no parallel provider schema is maintained.
    """
    source = bundle_schema(schema_dir, filename)

    def visit(node, path="$", optional=False):
        if not isinstance(node, dict):
            raise ProviderSchemaError(f"non_object_schema_node:{path}")
        if not node:
            raise ProviderSchemaError(f"unconstrained_schema_node:{path}")
        out = {}
        for key, value in node.items():
            if key in {"$schema", "$id", "title", "description", "default", "examples"}:
                if key in {"title", "description"}: out[key] = value
                continue
            if key == "type" and isinstance(value, list):
                non_null = [x for x in value if x != "null"]
                if len(non_null) + 1 != len(value) or not non_null:
                    raise ProviderSchemaError(f"unsupported_type_union:{path}")
                out["anyOf"] = [{"type": visit_type} for visit_type in non_null] + [{"type": "null"}]
                continue
            if key == "properties":
                out[key] = {name: visit(child, f"{path}.{name}", optional=(name not in node.get("required", []))) for name, child in value.items()}
                continue
            if key == "required":
                continue
            if key == "additionalProperties":
                if value is not False and node.get("type") == "object":
                    # Provider strict mode cannot express arbitrary keys losslessly.
                    raise ProviderSchemaError(f"open_object_not_provider_compatible:{path}")
                continue
            if key == "$defs":
                continue
            if key in {"$ref"}:
                raise ProviderSchemaError(f"unbundled_ref:{path}")
            if key == "items":
                out[key] = visit(value, f"{path}[]")
            elif key == "anyOf":
                out[key] = [visit(child, f"{path}.anyOf[{i}]") for i, child in enumerate(value)]
            elif key == "enum" and optional and None not in value:
                out["anyOf"] = [{"enum": value}, {"type": "null"}]
            else:
                out[key] = value
        if node.get("type") == "object":
            props = node.get("properties", {})
            out["additionalProperties"] = False
            out["required"] = list(props)
        # Structured Outputs requires a type on const-only schemas. JSON Schema
        # permits const without type, so infer the exact JSON type without
        # changing the accepted value set.
        if "const" in out and "type" not in out and "anyOf" not in out and "enum" not in out:
            value=out["const"]
            inferred=("null" if value is None else "boolean" if isinstance(value,bool) else
                      "integer" if isinstance(value,int) else "number" if isinstance(value,float) else
                      "string" if isinstance(value,str) else None)
            if inferred is None: raise ProviderSchemaError(f"unsupported_const_value:{path}")
            out["type"]=inferred
        if optional and "anyOf" not in out and out.get("type") != "null":
            out = {"anyOf": [out, {"type": "null"}]}
        return out

    compiled = visit(source)
    lint_provider_schema(compiled)
    return compiled


def lint_provider_schema(schema: dict) -> None:
    """Offline check against the documented Structured Outputs schema subset.

    This verifies only local schema shape. It does not verify model availability or
    send a request to the provider.
    """
    supported = {
        "type", "properties", "required", "additionalProperties", "items", "anyOf",
        "enum", "const", "title", "description", "minLength", "maxLength", "pattern",
        "format", "minItems", "maxItems", "minimum", "maximum", "exclusiveMinimum",
        "exclusiveMaximum", "multipleOf",
    }

    def walk(node, path="$", root=False):
        if not isinstance(node, dict):
            raise ProviderSchemaError(f"expected_schema_object:{path}")
        unknown=set(node)-supported
        if unknown:
            raise ProviderSchemaError(f"unsupported_schema_keywords:{path}:{','.join(sorted(unknown))}")
        if "type" not in node and "anyOf" not in node and "enum" not in node and "const" not in node:
            raise ProviderSchemaError(f"unsupported_schema_form:{path}")
        if root and node.get("type") != "object":
            raise ProviderSchemaError("root_schema_must_be_object")
        if "type" in node and node["type"] not in {"object", "array", "string", "number", "integer", "boolean", "null"}:
            raise ProviderSchemaError(f"unsupported_schema_type:{path}")
        if node.get("type") == "object":
            if node.get("additionalProperties") is not False:
                raise ProviderSchemaError(f"object_not_closed:{path}")
            props = node.get("properties", {})
            if set(node.get("required", [])) != set(props):
                raise ProviderSchemaError(f"not_all_properties_required:{path}")
            for key, child in props.items(): walk(child, f"{path}.{key}")
        if "items" in node: walk(node["items"], path+"[]")
        for i, child in enumerate(node.get("anyOf", [])): walk(child, f"{path}.anyOf[{i}]")
    walk(schema, root=True)


def normalize_provider_nulls(value, schema):
    """Remove provider nulls only for properties optional in the authoritative schema."""
    if isinstance(value,(dict,list)) and isinstance(schema,dict) and "anyOf" in schema:
        for child in schema["anyOf"]:
            try:
                if Draft202012Validator(child).is_valid(value): return normalize_provider_nulls(value,child)
            except Exception: pass
        return value
    if isinstance(value, dict) and isinstance(schema,dict):
        props=schema.get("properties",{}); required=set(schema.get("required",[])); out={}
        for key,val in value.items():
            child=props.get(key)
            if child is None: out[key]=val; continue
            if val is None and key not in required: continue
            out[key]=normalize_provider_nulls(val,child)
        return out
    if isinstance(value,list) and isinstance(schema,dict) and "items" in schema:
        return [normalize_provider_nulls(x,schema["items"]) for x in value]
    return value
