"""The evaluation harness: run the real agent on scripted victims and grade what it did, in code.

A scenario card (scenarios.toml) is a fraud case: the victim's messages, the true facts behind
them, the day it happens, and what a good agent must do (save the right facts, call the right
tools, put the urgent steps first, never promise what the rules don't give). The runner sends
the messages through the same agent loop and safety gates the chat uses, then grades the
result with deterministic checks: no model judges another model here.

    python -m fraud_recovery eval --list
    python -m fraud_recovery eval --model openai/gpt-oss-20b --pause 20
    python -m fraud_recovery eval --scenario card_taken_yesterday --scenario otp_in_message

Each run is saved as JSON under data/local/evals/ (gitignored) with the full transcript, so a
failure can be read turn by turn. Use made-up details only: free model tiers may keep them.
"""
