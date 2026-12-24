# Ripple

Ripple is the code for **EvoMind**, a research project on AI that understands
software repositories by combining a language model with a graph of the code.

The project is in **Phase 1**: turning a Git repository into a knowledge graph of
its files, classes, functions and the links between them. The language model, graph
neural network and continual learning belong to later phases and are not built yet.

## How it works

```
Git repository → load last commit → parse Python → extract entities and links
               → resolve links across files → knowledge graph (JSON or Neo4j)
```

Links that cannot be resolved with certainty are kept as unverified claims, separate
from facts. The graph also records which commits each fact was valid for.

## Setup

You need Git and Python 3.10 or later. Neo4j 5.6 or later is optional, and only
needed to store graphs in a database.

```sh
git clone https://github.com/now1die/Ripple.git
cd Ripple
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r knowledge_graph/requirements.txt
```

## Usage

Print a summary of what was extracted from a repository:

```sh
python main.py path/to/repo
```

Build its knowledge graph and save it as JSON:

```sh
python -m knowledge_graph path/to/repo --json output/graph.json
```

Store the graph in Neo4j. Run this again after new commits to update it:

```sh
export NEO4J_PASSWORD=...      # and NEO4J_URI if not bolt://localhost:7687
python -m knowledge_graph path/to/repo --name my-project --neo4j
```

Only committed files are analyzed. See the
[knowledge graph guide](knowledge_graph/README.md) for the schema, queries, and the
JSON format for adding facts from other tools.

## Project layout

| Path | Purpose |
|---|---|
| `ingestion/` | Loads a repository, detects languages and parses Python with Tree-sitter |
| `extraction/` | Extracts entities and resolves imports, calls and inheritance |
| `knowledge_graph/` | Builds, stores, versions and queries the graph |
| `tests/` | Automated tests |
| `main.py` | Command that prints an extraction summary |

## Phase 1 status

- [x] Load a repository and parse Python
- [x] Extract files, classes, functions, methods, imports, calls and inheritance
- [x] Store, version and query the graph in Neo4j
- [ ] Map tests to the code they cover
- [ ] Collect CI results, commit details, issues and pull requests

Current limits:

- Only Python is analyzed. Other files are listed but not parsed.
- Imports between packages in a `src/` folder are not resolved yet.
- Generated and vendored files are not excluded.
- A few links can be wrong, such as an import with a `try`/`except` fallback, where
  the last option is used.

## Tests

```sh
python -m pytest
```

Tests that need Neo4j are skipped by default. The
[knowledge graph guide](knowledge_graph/README.md#tests) explains how to run them.
