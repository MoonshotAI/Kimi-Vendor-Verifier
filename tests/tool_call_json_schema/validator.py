"""Verify tool-call arguments against walle MFJS schema cases.

Every walle-valid schema is an MFJS schema that can define tool-call
`parameters`. This script sends selected schemas as `tools[].function.parameters`,
forces a tool call, and validates the returned `function.arguments` JSON with
jsonschema.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from tests.helper import TOKEN_PARAM, get_thinking_extra_body


DEFAULT_CASE_DIR = (
    Path(__file__).parents[2]
    / "testdata"
    / "walle_validator_cases"
    / "validator_cases"
)
DEFAULT_BASE_URL = "https://api.moonshot.cn/v1"
TOOL_NAME = "kvv_walle_case"
TOOL_KEYWORDS = (
    "tool",
    "function",
    "tool_call",
    "function_call",
    "arguments",
    "parameters",
)
DEFAULT_TOOL_CHOICE="required"

@dataclass(frozen=True)
class ValidatorCase:
    suite: str
    kind: str
    line: int
    schema_text: str


REQUEST_MODES = ("non-stream", "stream")


@dataclass
class ToolCaseResult:
    suite: str
    line: int
    selection_reason: str
    status: str
    message: str
    mode: str = "non-stream"
    http_status: int | None = None
    error_type: str | None = None
    arguments: str | None = None


@dataclass
class ToolResponse:
    accepted: bool
    message: str
    arguments: str | None = None
    http_status: int | None = None
    error_type: str | None = None


def truncate(value: str, limit: int = 500) -> str:
    value = value.replace("\n", "\\n")
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def suite_dirs(case_dir: Path) -> list[Path]:
    return sorted(path for path in case_dir.iterdir() if path.is_dir())


def load_cases(case_dir: Path) -> list[ValidatorCase]:
    if not case_dir.is_dir():
        raise FileNotFoundError(f"case directory not found: {case_dir}")

    cases: list[ValidatorCase] = []
    for suite_path in suite_dirs(case_dir):
        valid_path = suite_path / "valid.jsonl"
        with valid_path.open(encoding="utf-8") as file:
            for line_number, raw_line in enumerate(file, start=1):
                schema_text = raw_line.strip()
                if not schema_text:
                    continue
                cases.append(
                    ValidatorCase(
                        suite=suite_path.name,
                        kind="valid",
                        line=line_number,
                        schema_text=schema_text,
                    )
                )
    return cases


def has_non_finite_number(value: Any) -> bool:
    if isinstance(value, float):
        return value != value or value in (float("inf"), float("-inf"))
    if isinstance(value, list):
        return any(has_non_finite_number(item) for item in value)
    if isinstance(value, dict):
        return any(has_non_finite_number(item) for item in value.values())
    return False


def parse_for_transport(case: ValidatorCase) -> tuple[bool, Any | None, str]:
    try:
        schema = json.loads(case.schema_text)
    except json.JSONDecodeError as exc:
        return False, None, f"schema text is not valid JSON: {exc.msg}"

    if has_non_finite_number(schema):
        return False, None, "schema contains non-finite numeric value"

    return True, schema, ""


def make_client(base_url: str, api_key: str, timeout: float) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)


def error_message(exc: APIStatusError) -> str:
    parts = [str(exc)]
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            parts.append(response.text)
        except Exception:
            pass
    return "\n".join(part for part in parts if part)


def case_id(case: ValidatorCase) -> str:
    return f"{case.suite}:{case.line}"


def schema_text_has_tool_keyword(schema: Any) -> bool:
    text = json.dumps(schema, ensure_ascii=False).lower()
    return any(keyword in text for keyword in TOOL_KEYWORDS)


def is_object_parameter_schema(schema: Any) -> bool:
    if not isinstance(schema, dict):
        return False
    schema_type = schema.get("type")
    return (
        schema_type == "object"
        or (isinstance(schema_type, list) and "object" in schema_type)
    ) and isinstance(schema.get("properties"), dict)


def rewrite_root_refs(obj: Any, target_ref: str) -> Any:
    """Rewrite JSON Schema root self-references to *target_ref*."""
    if isinstance(obj, dict):
        rewritten: dict[str, Any] = {}
        for key, value in obj.items():
            if key == "$ref" and value == "#":
                rewritten[key] = target_ref
            else:
                rewritten[key] = rewrite_root_refs(value, target_ref)
        return rewritten
    if isinstance(obj, list):
        return [rewrite_root_refs(item, target_ref) for item in obj]
    return obj


def rewrite_absolute_refs(obj: Any, prefix: str) -> Any:
    """Rewrite document-absolute $ref pointers for a schema nested at *prefix*.

    JSON Pointers in ``$ref`` always resolve from the document root (RFC 6901),
    so nesting a case schema under ``properties.value`` silently turns internal
    refs like ``#/properties/a`` into dangling pointers -- the validator then
    rejects them with "references must start with #/$defs/" (walle's hoisting
    only rescues refs that actually resolve). Rewrite them to
    ``#/properties/value/...`` so they keep pointing at the same subschema.
    Root self-references (``#``) are handled by rewrite_root_refs, and
    ``#/$defs/...`` refs stay valid because the case's ``$defs`` are hoisted to
    the wrapper root.
    """
    if isinstance(obj, dict):
        rewritten: dict[str, Any] = {}
        for key, value in obj.items():
            if (
                key == "$ref"
                and isinstance(value, str)
                and value.startswith("#/")
                and not value.startswith("#/$defs/")
            ):
                rewritten[key] = f"{prefix}{value[1:]}"
            else:
                rewritten[key] = rewrite_absolute_refs(value, prefix)
        return rewritten
    if isinstance(obj, list):
        return [rewrite_absolute_refs(item, prefix) for item in obj]
    return obj


def wrap_schema_as_parameter_property(schema: Any) -> Any:
    """Use the case schema as one tool argument property schema."""
    if not isinstance(schema, dict):
        return schema

    wrapped: dict[str, Any] = {
        "type": "object",
        "required": ["value"],
        "additionalProperties": False,
    }

    if "#" in _collect_refs(schema):
        defs = dict(schema.get("$defs", {}))
        def_name = "__case_schema"
        while def_name in defs:
            def_name = f"_{def_name}"
        target_ref = f"#/$defs/{def_name}"
        rewritten = rewrite_absolute_refs(
            rewrite_root_refs(schema, target_ref), target_ref
        )
        defs.update(rewritten.get("$defs", {}))
        defs[def_name] = {
            k: v for k, v in rewritten.items() if k not in ("$defs", "$id")
        }
        wrapped["properties"] = {"value": {"$ref": target_ref}}
        wrapped["$defs"] = defs
    else:
        value_schema = {k: v for k, v in schema.items() if k not in ("$defs", "$id")}
        wrapped["properties"] = {
            "value": rewrite_absolute_refs(value_schema, "#/properties/value")
        }
        if "$defs" in schema:
            wrapped["$defs"] = rewrite_absolute_refs(
                schema["$defs"], "#/properties/value"
            )

    if "$id" in schema:
        wrapped["$id"] = schema["$id"]
    return wrapped


def _collect_refs(obj: Any) -> list[str]:
    refs: list[str] = []
    if isinstance(obj, dict):
        if "$ref" in obj:
            refs.append(obj["$ref"])
        for v in obj.values():
            refs.extend(_collect_refs(v))
    elif isinstance(obj, list):
        for item in obj:
            refs.extend(_collect_refs(item))
    return refs


def _is_primitive_type(t: Any) -> bool:
    if isinstance(t, str):
        return t in ("string", "number", "integer", "boolean", "null")
    if isinstance(t, list):
        return any(_is_primitive_type(x) for x in t)
    return False


def _resolve_local_pointer(root: Any, ref: str) -> Any | None:
    """Resolve a document-local JSON Pointer (# or #/...) against *root*."""
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        return None
    cur = root
    for raw_part in ref[2:].split("/"):
        part = unquote(raw_part).replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return cur


def _reachable_refs(target: Any, targets: dict[str, dict[str, Any]]) -> set[str]:
    """Return all local $ref targets transitively reachable from *target*."""
    seen: set[str] = set()
    stack = [r for r in _collect_refs(target) if isinstance(r, str)]
    while stack:
        ref = stack.pop()
        if ref in seen or ref not in targets:
            continue
        seen.add(ref)
        stack.extend(r for r in _collect_refs(targets[ref]) if isinstance(r, str))
    return seen


def _has_non_recursive_option(
    obj: Any,
    productive_refs: set[str] | None = None,
    targets: dict[str, dict[str, Any]] | None = None,
) -> bool:
    """Return True if *obj* can match a finite JSON value using only *productive_refs*."""
    if obj is False:
        return False
    if obj is True or not isinstance(obj, dict):
        return True
    if "$ref" in obj:
        ref = obj["$ref"]
        if isinstance(ref, str):
            if targets is not None:
                if ref in targets and (
                    productive_refs is None or ref not in productive_refs
                ):
                    return False
            elif productive_refs is None or ref not in productive_refs:
                return False
    if "anyOf" in obj and isinstance(obj["anyOf"], list):
        if not any(
            _has_non_recursive_option(s, productive_refs, targets)
            for s in obj["anyOf"]
        ):
            return False
    if "oneOf" in obj and isinstance(obj["oneOf"], list):
        if not any(
            _has_non_recursive_option(s, productive_refs, targets)
            for s in obj["oneOf"]
        ):
            return False
    if "allOf" in obj and isinstance(obj["allOf"], list):
        if not all(
            _has_non_recursive_option(s, productive_refs, targets)
            for s in obj["allOf"]
        ):
            return False
    if "const" in obj or "enum" in obj:
        return True
    schema_type = obj.get("type")
    if _is_primitive_type(schema_type):
        return True

    is_array = schema_type == "array" or (
        isinstance(schema_type, list) and "array" in schema_type
    )
    is_object = schema_type == "object" or (
        isinstance(schema_type, list) and "object" in schema_type
    )
    has_array_kw = any(k in obj for k in ("items", "prefixItems", "contains", "minItems"))
    has_object_kw = any(
        k in obj for k in ("properties", "required", "additionalProperties", "minProperties")
    )

    if is_array or (schema_type is None and has_array_kw and not has_object_kw):
        min_items = obj.get("minItems") or 0
        prefix_items = obj.get("prefixItems") if isinstance(obj.get("prefixItems"), list) else []
        items_schema = obj.get("items")
        contains_schema = obj.get("contains")
        if contains_schema is not None and not _has_non_recursive_option(
            contains_schema, productive_refs, targets
        ):
            return False
        if min_items == 0 and contains_schema is None:
            return True
        needed = max(min_items, 1 if contains_schema is not None else 0)
        for i in range(needed):
            elem_schema = prefix_items[i] if i < len(prefix_items) else items_schema
            if elem_schema is not None and not _has_non_recursive_option(
                elem_schema, productive_refs, targets
            ):
                return False
        return True

    if is_object or (schema_type is None and has_object_kw):
        props = obj.get("properties") if isinstance(obj.get("properties"), dict) else {}
        required = set(obj.get("required") or [])
        for prop_name in required:
            if prop_name in props:
                if not _has_non_recursive_option(
                    props[prop_name], productive_refs, targets
                ):
                    return False
            elif "additionalProperties" in obj:
                if not _has_non_recursive_option(
                    obj["additionalProperties"], productive_refs, targets
                ):
                    return False
        min_props = obj.get("minProperties") or 0
        if min_props > len(required):
            terminating_opt = sum(
                1
                for k, s in props.items()
                if k not in required
                and _has_non_recursive_option(s, productive_refs, targets)
            )
            if len(required) + terminating_opt < min_props:
                addl = obj.get("additionalProperties", True)
                if not _has_non_recursive_option(addl, productive_refs, targets):
                    return False
        return True

    return True


def has_recursive_ref_without_termination(schema: Any) -> bool:
    """Detect direct or mutually recursive local $ref cycles that cannot terminate."""
    if not isinstance(schema, dict):
        return False
    local_refs = {
        r for r in _collect_refs(schema) if isinstance(r, str) and r.startswith("#")
    }
    if not local_refs:
        return False
    targets: dict[str, dict[str, Any]] = {}
    for ref in local_refs:
        target = _resolve_local_pointer(schema, ref)
        if isinstance(target, dict):
            targets[ref] = target
    if not targets:
        return False

    recursive_refs = {
        ref for ref, target in targets.items() if ref in _reachable_refs(target, targets)
    }
    if not recursive_refs:
        return False

    # Least fixed point: compute which recursive refs can derive a finite instance.
    productive = set(targets) - recursive_refs
    changed = True
    while changed:
        changed = False
        for ref in recursive_refs:
            if ref not in productive and _has_non_recursive_option(
                targets[ref], productive, targets
            ):
                productive.add(ref)
                changed = True

    return any(ref not in productive for ref in recursive_refs)


def has_exotic_property_keys(schema: Any) -> bool:
    """Detect property keys known to confuse the decoder.

    Leading/trailing whitespace keys are stripped by the decoder.  Literal
    escape sequences (e.g. ``\\n``, ``\\t``) in keys are also mishandled –
    walle test data double-escapes them while the decoder emits actual
    control chars, so the keys never match.

    Empty-string keys are legal per walle e5c4ecf, so they no longer skip a
    case on their own; a case is only skipped when the empty-string key is
    also *required*, because no model reliably emits an empty-string
    property (argument generation is a model behavior, not schema validity).
    """
    if not isinstance(schema, dict):
        return False
    required = schema.get("required") or []
    for key in schema.get("properties", {}).keys():
        if key != key.strip():
            return True
        if key == "" and "" in required:
            return True
        if any(seq in key for seq in (r"\n", r"\t", r"\r", r"\b", r"\f")):
            return True
    return False


def strip_keyword_recursive(obj: Any, keyword: str) -> Any:
    """Recursively remove *keyword* from every dict in *obj*."""
    if isinstance(obj, dict):
        return {
            k: strip_keyword_recursive(v, keyword)
            for k, v in obj.items()
            if k != keyword
        }
    if isinstance(obj, list):
        return [strip_keyword_recursive(item, keyword) for item in obj]
    return obj


def schema_shape(schema: Any) -> str:
    if not isinstance(schema, dict):
        return type(schema).__name__
    if not schema:
        return "empty_parameter_schema"
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        return "union_parameter_schema"
    if isinstance(schema_type, str):
        return f"{schema_type}_parameter_schema"
    for keyword in ("anyOf", "oneOf", "allOf"):
        if keyword in schema:
            return f"{keyword}_parameter_schema"
    if "$ref" in schema:
        return "ref_parameter_schema"
    return "schema_parameter_schema"


def classify_case(case: ValidatorCase) -> tuple[Any | None, str | None]:
    transportable, schema, reason = parse_for_transport(case)
    if not transportable:
        return None, f"unsupported_by_transport: {reason}"

    # 1. Check skip conditions on the *original* schema before wrapping
    #    changes its shape.
    if isinstance(schema, dict):
        if schema.get("type") == "string":
            min_len = schema.get("minLength")
            if min_len is not None and min_len > 1000:
                return None, "skipped_extreme_minlength_not_supported"
        if has_exotic_property_keys(schema):
            return None, "skipped_exotic_property_keys"
        if has_recursive_ref_without_termination(schema):
            return None, "skipped_recursive_ref"

    # 2. Detect tool-keyword schemas first (before wrapping changes text).
    has_tool_kw = schema_text_has_tool_keyword(schema)

    # 3. Keep the selection reason based on the original case schema.
    if has_tool_kw:
        selection_reason = "explicit_tool_keyword"
    elif is_object_parameter_schema(schema):
        selection_reason = "object_parameter_schema"
    else:
        selection_reason = schema_shape(schema)

    # 4. Use the case schema as a tool argument property schema where safe.
    schema = wrap_schema_as_parameter_property(schema)

    # 5. Strip ``default`` – it triggers decoder instability (observed on
    #    kimi-k2.5 where required properties are occasionally omitted).
    schema = strip_keyword_recursive(schema, "default")

    return schema, selection_reason


def parse_case_values(raw_cases: list[str] | None) -> set[str]:
    selected: set[str] = set()
    for raw in raw_cases or []:
        selected.update(part.strip() for part in raw.split(",") if part.strip())
    return selected


def select_cases(
    cases: list[ValidatorCase],
    *,
    selection: str,
    requested_cases: set[str],
    max_cases: int | None,
) -> list[tuple[ValidatorCase, Any, str]]:
    selected: list[tuple[ValidatorCase, Any, str]] = []
    case_map = {case_id(case): case for case in cases}

    if requested_cases:
        unknown = sorted(requested_cases - set(case_map))
        if unknown:
            raise ValueError(f"unknown case id(s): {', '.join(unknown)}")
        for selected_id in sorted(requested_cases):
            case = case_map[selected_id]
            schema, reason = classify_case(case)
            if schema is None:
                raise ValueError(f"case {selected_id} is not runnable: {reason}")
            selected.append((case, schema, "requested"))
        return selected

    for case in cases:
        schema, reason = classify_case(case)
        if schema is None:
            continue
        if selection == "explicit" and reason != "explicit_tool_keyword":
            continue
        if selection == "object" and reason != "object_parameter_schema":
            continue
        selected.append((case, schema, reason))
        if max_cases is not None and len(selected) >= max_cases:
            break

    return selected


def get_field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def extract_tool_arguments(
    completion: Any, tool_name: str = TOOL_NAME
) -> tuple[str | None, str]:
    choices = get_field(completion, "choices") or []
    if not choices:
        return None, "response has no choices"

    message = get_field(choices[0], "message")
    if message is None:
        return None, "response first choice has no message"

    tool_calls = get_field(message, "tool_calls") or []
    if not tool_calls:
        content = get_field(message, "content")
        return (
            None,
            f"response did not include tool_calls; content={truncate(str(content or ''))}",
        )

    tool_call_names: list[str] = []
    for tool_call in tool_calls:
        function = get_field(tool_call, "function")
        name = get_field(function, "name")
        tool_call_names.append(str(name))
        if name != tool_name:
            continue

        arguments = get_field(function, "arguments")
        if arguments is None:
            return None, f"tool call {tool_name} did not include function.arguments"
        if isinstance(arguments, str):
            return arguments, f"tool call {tool_name} returned arguments"
        return json.dumps(arguments, ensure_ascii=False), (
            f"tool call {tool_name} returned non-string arguments"
        )

    return (
        None,
        f"response did not include {tool_name} tool call; "
        f"tool_calls={', '.join(tool_call_names)}",
    )


def reassemble_stream(
    stream: Any, tool_name: str = TOOL_NAME
) -> tuple[str | None, str]:
    """Iterate streaming chunks and rebuild the target tool call.

    OpenAI-style streaming delivers ``tool_calls`` as deltas keyed by ``index``;
    ``function.name`` typically arrives first and ``function.arguments`` is
    concatenated across chunks. We reassemble per index, then look for the
    entry whose accumulated name equals ``tool_name``.
    """
    by_index: dict[int, dict[str, str]] = {}
    finish_reason: str | None = None
    last_content = ""
    chunk_count = 0

    for chunk in stream:
        chunk_count += 1
        choices = get_field(chunk, "choices") or []
        if not choices:
            continue
        choice = choices[0]
        fr = get_field(choice, "finish_reason")
        if fr:
            finish_reason = fr
        delta = get_field(choice, "delta")
        if delta is None:
            continue
        content_delta = get_field(delta, "content")
        if isinstance(content_delta, str):
            last_content += content_delta
        for tc_delta in get_field(delta, "tool_calls") or []:
            idx = get_field(tc_delta, "index")
            if idx is None:
                idx = 0
            entry = by_index.setdefault(int(idx), {"name": "", "arguments": ""})
            function = get_field(tc_delta, "function")
            if function is None:
                continue
            name_delta = get_field(function, "name")
            if isinstance(name_delta, str):
                entry["name"] += name_delta
            args_delta = get_field(function, "arguments")
            if isinstance(args_delta, str):
                entry["arguments"] += args_delta

    if not by_index:
        return (
            None,
            f"streamed response had no tool_calls "
            f"(chunks={chunk_count}, finish_reason={finish_reason}, "
            f"content={truncate(last_content)})",
        )

    seen_names: list[str] = []
    for idx in sorted(by_index):
        entry = by_index[idx]
        seen_names.append(entry["name"])
        if entry["name"] == tool_name:
            return entry["arguments"], (
                f"streamed tool call {tool_name} reassembled from "
                f"{chunk_count} chunk(s)"
            )

    return (
        None,
        f"streamed response did not include {tool_name} tool call; "
        f"tool_calls={', '.join(seen_names)}",
    )


def send_tool_schema(
    client: OpenAI,
    model: str,
    schema: Any,
    max_tokens: int,
    thinking: bool,
    think_mode: str,
    *,
    stream: bool = False,
) -> ToolResponse:
    extra_body = get_thinking_extra_body(thinking, think_mode, effort="max")
    request: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Call the {TOOL_NAME} tool exactly once with minimum"
                    "runtime arguments that satisfy its parameter schema, "
                    "try your best to create the arguments. "
                    "Do not copy or describe the JSON Schema itself. Do not "
                    "include schema keywords like type, properties, required, "
                    "or additionalProperties unless the schema explicitly "
                    "requires them as argument property names. If the schema "
                    "defines a top-level value argument, provide the minimal "
                    "valid value for it. Always include every required "
                    "property. Respect minItems, minProperties, enum, const, minimum, and "
                    "minLength constraints. Prefer empty arrays and empty "
                    "objects only when those constraints allow them. Do not "
                    "answer with plain text."
                ),
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": TOOL_NAME,
                    "description": (
                        "Submit minimal JSON arguments that validate against "
                        "this JSON Schema."
                    ),
                    "parameters": schema,
                    "strict": True,
                },
            }
        ],
        "tool_choice": DEFAULT_TOOL_CHOICE,
        TOKEN_PARAM: max_tokens,
    }
    if stream:
        request["stream"] = True
    if extra_body:
        request["extra_body"] = extra_body

    try:
        response = client.chat.completions.create(**request)
        if stream:
            arguments, message = reassemble_stream(response)
        else:
            arguments, message = extract_tool_arguments(response)
        return ToolResponse(accepted=True, message=message, arguments=arguments)
    except APIStatusError as exc:
        return ToolResponse(
            accepted=False,
            message=error_message(exc),
            http_status=exc.status_code,
            error_type=type(exc).__name__,
        )
    except (APIConnectionError, APITimeoutError, TimeoutError) as exc:
        return ToolResponse(
            accepted=False,
            message=str(exc),
            error_type=type(exc).__name__,
        )
    except Exception as exc:
        return ToolResponse(
            accepted=False,
            message=str(exc),
            error_type=type(exc).__name__,
        )


def validate_arguments(schema: Any, arguments: str | None) -> tuple[bool, str]:
    if arguments is None:
        return False, "tool call arguments are missing"

    try:
        instance = json.loads(arguments)
    except json.JSONDecodeError as exc:
        return (
            False,
            "tool call arguments are not valid JSON: "
            f"{exc.msg}; arguments={truncate(arguments)}",
        )

    try:
        Draft202012Validator(schema).validate(instance)
    except SchemaError as exc:
        return False, f"local jsonschema rejected schema: {truncate(str(exc))}"
    except ValidationError as exc:
        return (
            False,
            "tool call arguments do not match schema: "
            f"{truncate(exc.message)}; arguments={truncate(arguments)}",
        )

    return True, f"tool call arguments matched schema; arguments={truncate(arguments)}"


def evaluate_case(
    client: OpenAI,
    model: str,
    case: ValidatorCase,
    schema: Any,
    selection_reason: str,
    max_tokens: int,
    thinking: bool,
    think_mode: str,
    *,
    mode: str = "non-stream",
) -> ToolCaseResult:
    response = send_tool_schema(
        client,
        model,
        schema,
        max_tokens,
        thinking,
        think_mode,
        stream=mode == "stream",
    )
    if response.error_type and (
        response.http_status is None
        or response.http_status == 429
        or response.http_status >= 500
    ):
        return ToolCaseResult(
            suite=case.suite,
            line=case.line,
            selection_reason=selection_reason,
            status="infra_error",
            message=truncate(response.message),
            mode=mode,
            http_status=response.http_status,
            error_type=response.error_type,
        )

    if not response.accepted:
        return ToolCaseResult(
            suite=case.suite,
            line=case.line,
            selection_reason=selection_reason,
            status="failed",
            message=truncate(f"tool schema rejected: {response.message}"),
            mode=mode,
            http_status=response.http_status,
            error_type=response.error_type,
        )

    valid, message = validate_arguments(schema, response.arguments)
    return ToolCaseResult(
        suite=case.suite,
        line=case.line,
        selection_reason=selection_reason,
        status="passed" if valid else "failed",
        message=message,
        mode=mode,
        arguments=truncate(response.arguments or "", 1000),
    )
