# RAG Agent CLI Design

## Goal

Build a runnable CLI demo that turns a research question into tool calls, executes local paper-corpus tools, and returns an evidence-grounded answer.

## Scope

The first version is CLI-first. It does not include a web UI, long-running service, vector database, or new training. The trained adapter is used for tool-call planning when GPU inference is available, and a deterministic planner is available for local tests and smoke demos.

## Architecture

- `tools.paper_store.PaperStore` remains the local corpus interface.
- `agent.tool_executor.ToolExecutor` remains the tool execution boundary.
- `agent.research_agent.ResearchAgent` orchestrates planning, tool execution, observation formatting, and answer synthesis.
- `scripts.run_research_agent` is the CLI entrypoint.

## Data Flow

1. User provides a query.
2. Planner predicts JSON tool calls.
3. ToolExecutor runs those calls against parsed paper data.
4. Agent formats observations into a concise trace.
5. Agent synthesizes a grounded answer using only returned observations.

## Error Handling

Unknown tools, missing papers, malformed model output, and empty tool-call predictions are reported as structured trace items. The CLI still returns a final answer explaining what evidence was or was not found.

## Testing

Tests cover deterministic planning, JSON parsing fallback, tool execution, missing-paper handling, and final answer grounding. Model inference is intentionally not used in unit tests.
