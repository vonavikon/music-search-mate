"""Copies of third-party packages that the service keeps as a copy, not as a dependency.

injection_reaction: vonavikon/injection-reaction (a public repository).
The service is built without access to external repositories, so the code
lives as a copy and the version is pinned by a hash. It is updated by the
script scripts/vendor_injection_reaction.sh, the hash of the copy is kept by
tests/test_injection_reaction.py."""
