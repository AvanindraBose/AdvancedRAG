# Agentic RAG Pipeline: Revision Notes

These notes explain every node in my LangGraph pipeline in simple words: **what it does** and **why it exists**.

> Note: `evaluate_docs`, `build_prompt` and `generate` are described from my actual code. The other nodes are described from their names and the graph, so check them against my code if anything differs.

---

## 1. The big picture

A normal RAG pipeline is a straight line: **retrieve, then generate**. It breaks easily. If retrieval returns bad chunks, the LLM either hallucinates or gives a poor answer.

This pipeline is **agentic** because it makes decisions along the way:

- Do I even need to retrieve?
- Is the question too complex? Should I split it?
- Which tool should I use: the internal document or the web?
- Are the retrieved chunks actually good enough?
- If not, should I rewrite the query and try again?
- If I still fail, should I give up safely instead of guessing?

That last part (grade the retrieved documents, then correct course) is the core idea of **Corrective RAG (CRAG)**.

---

## 2. The flow

```mermaid
flowchart TD
    A[__start__] --> B[needs_retrieval]
    B -->|needs retrieval| C[check_decomposition]
    B -->|no retrieval needed| P[build_prompt]
    C -->|complex| D[decompose_query]
    C -->|simple| E[agent]
    D --> E
    E -->|calls a tool| F[tool_node: vector_store_search, web_search]
    E -->|no tool call| H[collect_tool_output]
    F --> G[check_retrieval_limit]
    G -->|can retrieve more| E
    G -->|limit reached| H
    H --> I[evaluate_docs]
    I -->|relevant docs found| P
    I -->|not relevant| J[rewrite_query]
    J -->|try again| E
    J -->|too many rewrites| P
    P --> K[generate]
    K --> L[__end__]
```

**Key point:** `build_prompt` sits right before `generate`. Every route that ends the pipeline passes through it, so the prompt is always built in one place.

---

## 3. State: the shared notebook

All nodes read from and write to one shared object, `AgenticRAGState`. Think of it as a notebook that every node can read and add to.

| Key | Meaning |
|---|---|
| `query` | The user's **original** question. Never overwritten. |
| `rewritten_query` | The improved query after a rewrite (if any). |
| `needs_decomposition` | True if the question was split into sub-queries. |
| `retrieved_docs` | Raw chunks returned by the tools. |
| `relevant_docs` | Only the chunks that passed grading. |
| `context` | The relevant chunks joined into one text block. |
| `is_relevant` | Did at least one chunk pass grading? |
| `rewrite_count` | How many times we have rewritten the query. |
| `constructed_prompt` | The final prompt text for the LLM (made by `build_prompt`). |
| `fallback` | True if we gave up and should return a safe message. |
| `generation` | The final answer. |

> Every key a node returns must exist in the state schema, or LangGraph silently drops it.

---

## 4. Node by node

### 4.1 `needs_retrieval`
**What it does:** Looks at the question and decides whether to search at all.

**Why:** Small talk like "hi, thanks!" doesn't need a vector search. Skipping retrieval saves time and money.

**Watch out:** If this wrongly says "no retrieval" for a company-specific question, the LLM answers from memory and may hallucinate. Bias it toward retrieving when unsure.

### 4.2 `check_decomposition`
**What it does:** Decides whether the question is complex, meaning it has several parts.
Example: *"How many sick and casual leave days do I get, and can I carry them forward?"*

**Why:** One vector search for a multi-part question gives mixed, mediocre results. Splitting it gives each part a focused search.

### 4.3 `decompose_query`
**What it does:** Splits a complex question into smaller sub-queries.

**Why:** Each sub-query retrieves its own best chunks, so nothing gets missed. It sets `needs_decomposition = True`, which later tells `build_prompt` to ask for one combined answer.

### 4.4 `agent`
**What it does:** The "brain" that chooses which tool to call: `vector_store_search` or `web_search`.

**Why:** Different questions need different sources.
- Internal policy question → vector store.
- General or external fact → web search.

**Watch out:** Web search on an internal question (for example "What is Zentravia's sabbatical policy?") returns *other* companies' policies, which can look right but be wrong. Write clear tool descriptions so the agent picks correctly.

### 4.5 `tool_node`
**What it does:** Actually runs the tool the agent picked, either `vector_store_search` or `web_search`.

**Why:** It separates *deciding* (the agent) from *doing* (the tool), which is the standard tool-calling loop.

### 4.6 `check_retrieval_limit`
**What it does:** Counts how many times we have retrieved. If under the limit, it goes back to `agent`. Otherwise it moves on.

**Why:** Prevents infinite loops and runaway cost. An agent left alone could keep calling tools forever.

### 4.7 `collect_tool_output`
**What it does:** Gathers the results from the tool calls into `retrieved_docs`.

**Why:** Tool outputs arrive as messages in different shapes. This node turns them into a clean list of documents that the grader can handle.

**Watch out:** Truncating or merging carelessly can cut off conditions like "only after probation", so the LLM later answers from half a rule.

### 4.8 `evaluate_docs` (the grader)
**What it does:**
1. Removes duplicate chunks (reruns often return the same ones).
2. Asks the LLM about **each chunk**: *"Does this passage contain the information needed to answer the question?"*
3. Keeps only the chunks that pass, as `relevant_docs`.
4. Builds `context` with a source label on each chunk.
5. Sets `is_relevant = True` if at least one chunk passed.

**Why:** This is the **correction** step of CRAG. Vector search returns the *closest* chunks, not necessarily *correct* ones. Without grading, bad chunks go straight to the LLM.

**Important detail:** The grader is told that being on the same topic is **not enough**. Example: for "Can unused sick leave be encashed?", the annual-leave encashment section is on-topic but does **not** answer the question, so it must be rejected.

**Tips used:**
- A short `reasoning` field comes *before* the verdict, so the LLM thinks first.
- Chunks are graded in a batch (parallel), which is faster.
- Temperature 0, so the grading is repeatable.

### 4.9 `rewrite_query`
**What it does:** If grading failed, rewrites the query to be clearer or to use different words, then increases `rewrite_count`.

**Why:** Often the retrieval failed only because the user's wording didn't match the document's wording.

**Watch out:** A rewrite can drift and drop a constraint like "during probation". That is why `generate` always receives the **original** `query`.

### 4.10 `build_prompt` (new, runs just before `generate`)
**What it does:** Builds the exact instructions the LLM will follow, based on what happened earlier in the run. It writes the result into `constructed_prompt`.

It follows these steps in order:

| Situation | What `build_prompt` does |
|---|---|
| Rewrites reached 3 and nothing relevant was found | Returns `"FALLBACK"` (and `fallback = True`) so the LLM is **never called**. |
| Always | Adds base rules: use only the context, never invent facts, say what is missing, stay concise. |
| `needs_decomposition` is true | Adds: "combine all sub-answers into one coherent answer." |
| `rewritten_query` exists | Adds: "answer the user's original intent, not the reformulated wording." |
| Context is from the internal document only | Adds: "treat it as authoritative; don't stretch a rule beyond what it says." |
| Context is from the web only | Adds: "only state what results support; cite URLs." |
| Context is from both | Adds: "internal document wins if they conflict; cite web URLs." |
| No context at all | Adds: "tell the user the documents didn't contain this; don't guess company-specific details." |

**Why it exists:**
- **One place for all prompt logic.** `generate` stays simple, and prompt changes are easy to find.
- **The LLM gets the right instructions for the situation.** A web-only answer needs different care than an internal-policy answer.
- **It reduces hallucination.** The rules are tailored (for example "don't extend a rule") instead of a generic "be helpful".
- **It handles the give-up case safely** by passing the `FALLBACK` signal to `generate`.

### 4.11 `generate`
**What it does:**
1. If `fallback` is true (or the prompt is empty or `"FALLBACK"`), returns a fixed safe message **without calling the LLM**.
2. Otherwise calls the LLM with `constructed_prompt` as the system message and the **original** `query` as the user message.

**Why:**
- A sentinel string like `"FALLBACK"` must never reach the model, or it will improvise.
- Using the original query (not the rewritten one) keeps the answer matched to what the user really asked.

---

## 5. Example walk-throughs (Zentravia handbook)

**Example 1: easy question.**
*"How many leave days can I carry forward, and when do they expire?"*
`needs_retrieval` → yes → `agent` → `vector_store_search` → `evaluate_docs` passes the leave-policy chunk → `build_prompt` (internal-document branch) → `generate` → "8 days, expiring on 31 March."

**Example 2: not in the document.**
*"How many months of sabbatical leave do I get?"*
Retrieval returns leave chunks → `evaluate_docs` rejects them (they don't mention sabbaticals) → `rewrite_query` → retry → still no match → after 3 rewrites `build_prompt` returns `FALLBACK` → `generate` returns the safe message instead of inventing an answer.

**Example 3: near-miss.**
*"Can unused sick leave be encashed when I resign?"*
The annual-leave encashment chunk is on-topic but doesn't mention sick leave. A strict grader rejects it, which stops the LLM from wrongly extending the annual-leave rule.

---

## 6. Where hallucination can still creep in

1. `needs_retrieval` skips retrieval for a company-specific question.
2. The agent answers without calling any tool.
3. `web_search` used for an internal question returns other companies' policies.
4. The grader accepts topical but non-answering chunks (false positives).
5. `rewrite_query` drifts from the user's meaning.
6. The `FALLBACK` sentinel reaches the LLM instead of being handled.
7. `collect_tool_output` truncates a chunk and loses a condition.
8. The LLM fills gaps from general knowledge (use low temperature and strict prompts).

---

## 7. Quick interview summary

> "My pipeline is an agentic, corrective RAG built in LangGraph. It first decides whether retrieval is needed and whether to split a complex question. An agent picks between the vector store and web search, in a loop with a retrieval limit. The retrieved chunks are graded one by one by an LLM; if none are good, the query is rewritten and retried, up to three times. A `build_prompt` node then builds situation-specific instructions, and if all attempts failed it triggers a fallback so `generate` returns a safe message instead of hallucinating."

## 8. CRAG connection

| CRAG idea | In my pipeline |
|---|---|
| Retrieve | `agent` + `tool_node` |
| Grade the documents | `evaluate_docs` |
| Correct (rewrite or web search) | `rewrite_query`, `web_search` |
| Generate from cleaned context | `build_prompt` + `generate` |
| Safe failure | `FALLBACK` path |