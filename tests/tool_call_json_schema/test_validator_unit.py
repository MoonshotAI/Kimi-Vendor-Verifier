"""Offline unit tests for schema wrapping and recursive cycle detection."""

from __future__ import annotations

import jsonschema
import pytest

from tests.tool_call_json_schema.validator import (
    has_recursive_ref_without_termination,
    validate_arguments,
    wrap_schema_as_parameter_property,
)


def test_wrap_schema_rewrites_absolute_refs_inside_defs() -> None:
    schema = {
        "$defs": {"elem": {"$ref": "#/items"}},
        "type": "array",
        "items": {"type": "string"},
        "prefixItems": [{"$ref": "#/$defs/elem"}],
    }
    jsonschema.Draft202012Validator(schema).validate(["hello"])
    wrapped = wrap_schema_as_parameter_property(schema)
    assert wrapped["$defs"]["elem"]["$ref"] == "#/properties/value/items"
    ok, msg = validate_arguments(wrapped, '{"value": ["hello"]}')
    assert ok, msg


def test_wrap_schema_rewrites_absolute_refs_with_root_self_ref() -> None:
    schema = {
        "type": "array",
        "items": {"anyOf": [{"type": "string"}, {"$ref": "#"}]},
        "contains": {"$ref": "#/items"},
    }
    jsonschema.Draft202012Validator(schema).validate(["hello"])
    wrapped = wrap_schema_as_parameter_property(schema)
    assert wrapped["$defs"]["__case_schema"]["contains"]["$ref"] == "#/$defs/__case_schema/items"
    ok, msg = validate_arguments(wrapped, '{"value": ["hello"]}')
    assert ok, msg


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        # Direct non-terminating object self-ref with primitive sibling
        (
            {
                "$defs": {
                    "Node": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"},
                            "next": {"$ref": "#/$defs/Node"},
                        },
                        "required": ["id", "next"],
                    }
                },
                "$ref": "#/$defs/Node",
            },
            True,
        ),
        # Terminating nullable linked-list node
        (
            {
                "$defs": {
                    "Node": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]},
                            "value": {"type": "number"},
                        },
                        "required": ["value", "next"],
                    }
                },
                "$ref": "#/$defs/Node",
            },
            False,
        ),
        # Mutually recursive A <-> B without termination
        (
            {
                "$defs": {
                    "A": {
                        "type": "object",
                        "properties": {"b": {"$ref": "#/$defs/B"}},
                        "required": ["b"],
                    },
                    "B": {
                        "type": "object",
                        "properties": {"a": {"$ref": "#/$defs/A"}},
                        "required": ["a"],
                    },
                },
                "$ref": "#/$defs/A",
            },
            True,
        ),
        # Mutually recursive A <-> B with optional escape on B
        (
            {
                "$defs": {
                    "A": {
                        "type": "object",
                        "properties": {"b": {"$ref": "#/$defs/B"}},
                        "required": ["b"],
                    },
                    "B": {
                        "type": "object",
                        "properties": {"a": {"$ref": "#/$defs/A"}},
                    },
                },
                "$ref": "#/$defs/A",
            },
            False,
        ),
        # Root self-ref cycle
        (
            {
                "type": "object",
                "properties": {"self": {"$ref": "#"}},
                "required": ["self"],
            },
            True,
        ),
        # Array cycles: minItems >= 1 non-terminating vs minItems == 0 terminating
        (
            {
                "$defs": {
                    "N": {"type": "array", "items": {"$ref": "#/$defs/N"}, "minItems": 1}
                },
                "$ref": "#/$defs/N",
            },
            True,
        ),
        (
            {
                "$defs": {
                    "N": {"type": "array", "items": {"$ref": "#/$defs/N"}, "minItems": 0}
                },
                "$ref": "#/$defs/N",
            },
            False,
        ),
        # Terminating minItems == 1 via prefixItems or anyOf
        (
            {
                "$defs": {
                    "N": {
                        "type": "array",
                        "prefixItems": [{"type": "string"}],
                        "items": {"$ref": "#/$defs/N"},
                        "minItems": 1,
                    }
                },
                "$ref": "#/$defs/N",
            },
            False,
        ),
        (
            {
                "$defs": {
                    "N": {
                        "type": "array",
                        "items": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/N"}]},
                        "minItems": 1,
                    }
                },
                "$ref": "#/$defs/N",
            },
            False,
        ),
        # minProperties >= 1 with additionalProperties: False non-terminating
        (
            {
                "$defs": {
                    "N": {
                        "type": "object",
                        "properties": {"a": {"$ref": "#/$defs/N"}},
                        "additionalProperties": False,
                        "minProperties": 1,
                    }
                },
                "$ref": "#/$defs/N",
            },
            True,
        ),
        # RFC-6901 escaped pointer (~1 / ~0)
        (
            {
                "$defs": {
                    "a/b~c": {
                        "type": "object",
                        "properties": {"x": {"$ref": "#/$defs/a~1b~0c"}},
                        "required": ["x"],
                    }
                },
                "$ref": "#/$defs/a~1b~0c",
            },
            True,
        ),
    ],
)
def test_has_recursive_ref_without_termination(schema: dict, expected: bool) -> None:
    assert has_recursive_ref_without_termination(schema) is expected
