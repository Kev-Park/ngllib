"""Interactive proofreading viewer with FlyWire's UI and bindings.

    python -m ngllib.proofread.app --dataset sandbox

`viewer.Viewer` is the engine (state, bindings, tiles, meshes, edit tools,
frames); `server` serves the browser front end in `static/` over one local
WebSocket.
"""
