"""Test harness helpers: synthetic mail corpus, fake LLM server, network guard.

The fixtures that use them are in tests/conftest.py.
"""

# A made-up API key. Tests that check the key never leaks into logs or
# exception text search for this exact string.
DUMMY_KEY = "sk-or-v1-DUMMY-test-key-not-real-0000000000000000"
