"""Proofreading on top of ngllib: the live segmentation graph, edits, and
FlyWire's edit tools as a UI-independent state machine.

    graph = ChunkedGraph.from_source(seg_url)                  # read-only
    edits = LocalEdits(graph, ChunkGeometry.from_cloudvolume(cv))   # sandboxed
    renderer = SimulatorRenderer(dataset=..., edits=edits)
    env = ProofreadingEnvironment(backend=renderer)
"""

from .chunkedgraph import ChunkedGraph, EditError, EditResult, Point, api_url_from_source
from .geometry import ChunkGeometry
from .local import SYNTHETIC_BASE, LocalEdits
from .remote import RemoteEdits
from .session import Pick, ProofreadingSession, apply_edit


def __getattr__(name):
    if name == "ProofreadingEnvironment":   # lazy: pulls in gymnasium via the env
        from .env import ProofreadingEnvironment

        return ProofreadingEnvironment
    raise AttributeError(name)


__all__ = [
    "ChunkedGraph", "ChunkGeometry", "EditError", "EditResult", "LocalEdits", "Pick", "Point",
    "ProofreadingEnvironment", "ProofreadingSession", "RemoteEdits", "SYNTHETIC_BASE",
    "api_url_from_source", "apply_edit",
]
