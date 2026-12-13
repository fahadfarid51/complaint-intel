# Architecture

## System view

```mermaid
flowchart LR
    subgraph Data["Data (real, public)"]
        A["CFPB narratives archive<br/>Dec 2011 – Aug 2026"] --> B["prepare.py<br/>clean · dedupe · temporal split"]
    end

    subgraph Models["Models"]
        B --> C[Fine-tuned RoBERTa<br/>triage]
        B --> D[RAG index<br/>past complaints]
        B --> E["Calibrated risk model<br/>P(monetary relief)"]
        B --> F[Teacher LLM labels] --> G[LoRA student<br/>fact extraction]
    end

    subgraph Bench["Benchmark (same out-of-time test set)"]
        H["zero-shot · few-shot · RAG · fine-tuned · hybrid"]
    end
    C --> H
    D --> H

    subgraph Serve["Serving"]
        S["service.py<br/>one shared layer"]
        M[MCP server<br/>tools for any MCP client]
        subgraph A2A["A2A agents, each with an Agent Card"]
            I[Intake] --> R[Risk]
            I --> P[Precedent]
            R --> Q[Response]
            P --> Q
            O[Orchestrator] -.discovers + calls.-> I
        end
    end
    C & D & E & G --> S
    S --> M
    S --> A2A
    Q --> HUMAN[["Analyst approval<br/>TASK_STATE_INPUT_REQUIRED"]]
```

## MCP vs A2A in this project

| | MCP | A2A |
|---|---|---|
| Connects | an agent **to tools and data** | **agents to each other** |
| Here | `mcp_server/server.py`: 5 read-only tools + 1 resource | `agents/`: 4 specialists + orchestrator |
| Discovery | client lists tools | client fetches `/.well-known/agent-card.json` |
| Call | `tools/call` | JSON-RPC `SendMessage` → `Task` |
| Who uses it | Claude Desktop or any MCP client | other agents, possibly owned by other teams |

Both sit on the same `service.py`, so the models are loaded once and behave identically whichever way they are reached.

## Why separate agents instead of one big prompt

- **Ownership:** in a bank, triage, risk and response belong to different teams with different approval processes. Separate agents map onto that.
- **Different tools per agent:** intake needs a GPU model, precedent needs the vector index, response needs an LLM. Each scales on its own.
- **Auditability:** every hop is a task with a state and an artifact, so the trace shows what each agent concluded.
- **Safety by design:** only the response agent writes text for a consumer, and its task always ends in `TASK_STATE_INPUT_REQUIRED`.

## Workflow timing

Intake runs first; risk and precedent run in parallel (they only depend on intake); response waits for both.
The orchestrator records per-agent latency in `trace`.
