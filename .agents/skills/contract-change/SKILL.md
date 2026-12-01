---
name: contract-change
description: Use when changing the shared data contracts in src/polare/contracts.py (adding, renaming or removing a model or field).
---
The user wants to change the shared contract as described in their request.

1. Classify the change: ADDITIVE (new optional field / new model) or BREAKING (rename, removal, type change, new required field).
2. Search the whole repo for every usage of the affected model/field and list the files and owners (see the ownership table in AGENTS.md).
3. If BREAKING: stop and draft a short team message (3 lines) explaining the change and who must update what. Do not edit yet.
4. If ADDITIVE: edit contracts.py, bump CONTRACT_VERSION patch number, run `make schemas && make test`, and commit with message `contract: <summary>`.
