"""Deterministic report-local identifiers. Event instances are never merged here."""
from __future__ import annotations
import uuid

NAMESPACE = uuid.UUID("e8450069-9bce-45de-b33f-bdf2eae0c1f3")


def stable_id(report_id: str, narrative_sha256: str, node_class: str, local_id: str) -> str:
    name = "|".join((report_id, narrative_sha256, node_class, local_id))
    return f"{node_class.lower()}:{uuid.uuid5(NAMESPACE, name).hex}"


def edge_id(report_id: str, narrative_sha256: str, stage: str, local_id: str) -> str:
    name = "|".join((report_id, narrative_sha256, stage, local_id))
    return f"edge:{uuid.uuid5(NAMESPACE, name).hex}"
