# RAG Agent CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CLI Research Agent that predicts tool calls, executes local paper tools, and returns an evidence-grounded answer.

**Architecture:** Add a focused orchestration module in `agent/research_agent.py`, keeping corpus access in `PaperStore` and tool execution in `ToolExecutor`. Add a CLI wrapper in `scripts/run_research_agent.py` and unit tests that use deterministic planners.

**Tech Stack:** Python standard library, existing `PaperStore`, existing `ToolExecutor`, optional `transformers`/`peft` for adapter-backed planning.

---

### Task 1: Agent Orchestration

**Files:**
- Create: `agent/research_agent.py`
- Test: `tests/test_research_agent.py`

- [ ] Write tests for deterministic tool planning, execution, and grounded answer synthesis.
- [ ] Implement `ResearchAgent`, `HeuristicToolCallPlanner`, `ModelToolCallPlanner`, and answer synthesis.
- [ ] Run `python -m unittest tests.test_research_agent`.

### Task 2: CLI Entrypoint

**Files:**
- Create: `scripts/run_research_agent.py`
- Test: `tests/test_research_agent_cli.py`

- [ ] Write a CLI smoke test that calls `main()` with a deterministic planner mode.
- [ ] Implement CLI arguments for query, paths, planner mode, model, adapter, and output JSON.
- [ ] Run `python -m unittest tests.test_research_agent_cli`.

### Task 3: Verification and Server Smoke

**Files:**
- Modify: `README.md`

- [ ] Document the CLI command.
- [ ] Run `python -m unittest discover -s tests`.
- [ ] Sync changed files to `/work/chenyi/research-agent-training`.
- [ ] Run server tests and one CLI smoke demo.
