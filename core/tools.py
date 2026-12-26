"""
AutoResearcher Tool Registry

Each agent gets a minimal tool set (3-5 tools) instead of all tools.
This reduces token overhead per API call significantly.
"""

import json
import logging
import shlex
from pathlib import Path

from .execution import ExecutionBackend, normalize_relative_path

logger = logging.getLogger("autoresearcher.tools")


class ToolRegistry:
    """Manages tools available to agents.

    Design principle: minimal tool sets per agent.
    - Leader: log_memory, write_file, read_file
    - Idea Agent: search_papers, search_arxiv, get_paper, write_file, read_file
    - Code Agent: run_shell, launch_experiment, write_file, read_file, list_files,
      list_tree, search_code
    - Writing Agent: write_file, read_file, list_files, search_code

    Fewer tools = fewer tokens in each API call = lower cost.
    """

    def __init__(self, backend: ExecutionBackend, queue=None):
        self.backend = backend
        self.queue = queue
        self._protected_files = {"state.json", "MEMORY_LOG.md", "PROJECT_BRIEF.md", ".lock"}

    def get_tools_for(self, agent_type: str) -> list[dict]:
        """Get tool definitions for a specific agent type."""
        tool_map = {
            "leader": [self._tool_log_memory, self._tool_write_file, self._tool_read_file],
            "idea": [
                self._tool_search_papers,
                self._tool_search_arxiv,
                self._tool_get_paper,
                self._tool_write_file,
                self._tool_read_file,
            ],
            "code": [
                self._tool_run_shell,
                self._tool_launch_experiment,
                self._tool_enqueue_experiment,
                self._tool_write_file,
                self._tool_read_file,
                self._tool_list_files,
                self._tool_list_tree,
                self._tool_search_code,
            ],
            "writing": [
                self._tool_write_file,
                self._tool_read_file,
                self._tool_list_files,
                self._tool_search_code,
            ],
        }
        return tool_map.get(agent_type, [])

    def execute_tool(self, name: str, args: dict) -> str:
        """Execute a tool by name and return the result."""
        handlers = {
            "run_shell": self._exec_run_shell,
            "launch_experiment": self._exec_launch_experiment,
            "enqueue_experiment": self._exec_enqueue_experiment,
            "write_file": self._exec_write_file,
            "read_file": self._exec_read_file,
            "list_files": self._exec_list_files,
            "list_tree": self._exec_list_tree,
            "search_code": self._exec_search_code,
            "search_papers": self._exec_search_papers,
            "search_arxiv": self._exec_search_arxiv,
            "get_paper": self._exec_get_paper,
            "log_memory": self._exec_log_memory,
        }

        handler = handlers.get(name)
        if not handler:
            return json.dumps({"error": f"Unknown tool: {name}"})

        try:
            return handler(**args)
        except Exception as e:
            logger.error(f"Tool {name} failed: {e}")
            return json.dumps({"error": str(e)})

    # --- Tool Definitions (for API schema) ---

    @property
    def _tool_run_shell(self) -> dict:
        return {
            "name": "run_shell",
            "description": "Run a shell command and return output. Use for quick checks, file ops, git commands. For long-running training, use launch_experiment instead.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default: 120)", "default": 120},
                },
                "required": ["command"],
            },
        }

    @property
    def _tool_enqueue_experiment(self) -> dict:
        return {
            "name": "enqueue_experiment",
            "description": (
                "Put a training run into the persistent training queue instead of launching "
                "it now. Use this when the leader gives you several independent experiments "
                "that do not depend on each other's results: prepare all scripts, then enqueue "
                "them in order. The harness runs them with bounded parallelism and evaluates "
                "each result contract separately."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Short label for this run"},
                    "command": {"type": "string", "description": "Training command to run"},
                    "log_file": {"type": "string", "description": "Path for stdout/stderr log"},
                    "result_file": {
                        "type": "string",
                        "description": "Where this run writes its result.json contract (must be unique per run)",
                    },
                    "hypothesis": {"type": "string", "description": "What this run tests"},
                    "success_criteria": {"type": "string", "description": "How to judge success"},
                    "gpu": {"type": "string", "description": "CUDA_VISIBLE_DEVICES value"},
                },
                "required": ["command", "log_file", "result_file"],
            },
        }

    @property
    def _tool_launch_experiment(self) -> dict:
        return {
            "name": "launch_experiment",
            "description": "Launch a long-running experiment via nohup. Returns PID for monitoring. Use this for training runs, not run_shell.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Training command to run"},
                    "log_file": {"type": "string", "description": "Path for stdout/stderr log"},
                    "gpu": {"type": "string", "description": "CUDA_VISIBLE_DEVICES value"},
                },
                "required": ["command", "log_file"],
            },
        }

    @property
    def _tool_write_file(self) -> dict:
        return {
            "name": "write_file",
            "description": "Write content to a file. Cannot overwrite protected files (state.json, MEMORY_LOG.md, PROJECT_BRIEF.md).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace"},
                    "content": {"type": "string", "description": "Content to write"},
                },
                "required": ["path", "content"],
            },
        }

    @property
    def _tool_read_file(self) -> dict:
        return {
            "name": "read_file",
            "description": (
                "Read a file's contents. For large files, pass start_line/end_line "
                "to read just a slice (1-indexed, inclusive) with line numbers, "
                "instead of being truncated at 10K chars."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace"},
                    "start_line": {"type": "integer", "description": "First line to read (1-indexed). Optional."},
                    "end_line": {"type": "integer", "description": "Last line to read (1-indexed, inclusive). Optional."},
                },
                "required": ["path"],
            },
        }

    @property
    def _tool_list_files(self) -> dict:
        return {
            "name": "list_files",
            "description": "List files in a single directory (non-recursive). Use list_tree for a recursive overview.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path relative to workspace", "default": "."},
                },
            },
        }

    @property
    def _tool_list_tree(self) -> dict:
        return {
            "name": "list_tree",
            "description": (
                "Recursively list the directory tree (depth-limited) to understand repo "
                "structure in one call. Skips .git, __pycache__, node_modules and similar. "
                "Directories end with '/'."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Root directory relative to workspace", "default": "."},
                    "max_depth": {"type": "integer", "description": "Max recursion depth (default: 3)", "default": 3},
                    "max_entries": {"type": "integer", "description": "Max entries to return (default: 300)", "default": 300},
                },
            },
        }

    @property
    def _tool_search_code(self) -> dict:
        return {
            "name": "search_code",
            "description": (
                "Search file contents for a regular expression across the workspace "
                "(grep-style). Returns matching file path, line number, and line text. "
                "Use this to locate where something is defined or used before reading files."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression to search for"},
                    "path": {"type": "string", "description": "Directory/file to search under (default: whole workspace)", "default": "."},
                    "max_results": {"type": "integer", "description": "Max matches to return (default: 50)", "default": 50},
                    "ignore_case": {"type": "boolean", "description": "Case-insensitive search (default: false)", "default": False},
                },
                "required": ["pattern"],
            },
        }

    @property
    def _tool_search_papers(self) -> dict:
        return {
            "name": "search_papers",
            "description": "Search for academic papers via Semantic Scholar API.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "description": "Max results (default: 10)", "default": 10},
                    "year": {"type": "string", "description": "Year filter, e.g. '2024-2026'"},
                },
                "required": ["query"],
            },
        }

    @property
    def _tool_search_arxiv(self) -> dict:
        return {
            "name": "search_arxiv",
            "description": (
                "Search arXiv directly for the most recent preprints (Semantic Scholar "
                "indexing lags by days). Returns title, arXiv id, authors, published date, "
                "and abstract. Prefer this for very recent work; use search_papers for "
                "citation counts and venue coverage."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "limit": {"type": "integer", "description": "Max results (default: 10)", "default": 10},
                    "category": {"type": "string", "description": "Optional arXiv category filter, e.g. 'cs.CV', 'cs.LG'"},
                },
                "required": ["query"],
            },
        }

    @property
    def _tool_get_paper(self) -> dict:
        return {
            "name": "get_paper",
            "description": (
                "Fetch full details for one paper by id: a Semantic Scholar paperId, "
                "'arXiv:2401.01234', 'DOI:...', or 'CorpusId:...'. Returns abstract plus "
                "the top references and citations, so you can snowball through the "
                "citation graph to find closely related work."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "paper_id": {"type": "string", "description": "Paper id, e.g. 'arXiv:2401.01234' or a Semantic Scholar paperId"},
                    "include_references": {"type": "boolean", "description": "Include outgoing references (default: true)", "default": True},
                    "include_citations": {"type": "boolean", "description": "Include incoming citations (default: true)", "default": True},
                },
                "required": ["paper_id"],
            },
        }

    @property
    def _tool_log_memory(self) -> dict:
        return {
            "name": "log_memory",
            "description": "Log an entry to the memory system. Use 'milestone' for key results, 'decision' for routine decisions.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["milestone", "decision"]},
                    "entry": {"type": "string", "description": "Content to log"},
                },
                "required": ["type", "entry"],
            },
        }

    # --- Tool Implementations ---

    def _normalize_path(self, path: str) -> str:
        """Validate a tool-visible path and keep it workspace-relative."""
        return normalize_relative_path(path)

    # 危险可执行文件：出现在任何一段命令的开头都会被拒绝。
    DANGEROUS_BINS = {
        "rm",
        "sudo",
        "su",
        "mkfs",
        "dd",
        "shutdown",
        "reboot",
        "poweroff",
        "halt",
    }
    # 复合命令的分段符号；每段开头都可能是另一个可执行文件。
    CONTROL_OPS = {"&&", "||", ";", "|", "&"}

    def _validate_command(self, command: str) -> str:
        """只做词法校验，命令本身交给 /bin/sh 执行。

        之前这里把命令 shlex 切开、直接把 argv 交给 subprocess。模型写
        ``mkdir -p logs && python3 train.py --lr 0.1`` 时，``&&`` 之后的词全被
        mkdir 当成了操作数，于是在工作区里建出一堆叫 ``--lr``、``0.1`` 的空目录。
        复合命令必须经 shell 解释，否则语义完全错位。
        """
        if not command or not command.strip():
            raise ValueError("Command cannot be empty")

        try:
            tokens = shlex.split(command)
        except ValueError as exc:
            raise ValueError(f"Invalid command syntax: {exc}") from exc
        if not tokens:
            raise ValueError("Command cannot be empty")

        expect_executable = True
        skip_redirect_target = False
        for token in tokens:
            if skip_redirect_target:
                skip_redirect_target = False
                continue
            if token in self.CONTROL_OPS:
                expect_executable = True
                continue
            if token.startswith(">") or token.startswith("<"):
                # 重定向目标不是可执行文件，跳过下一个词
                skip_redirect_target = token in (">", ">>", "<", "2>")
                expect_executable = False
                continue
            if expect_executable:
                if Path(token).name in self.DANGEROUS_BINS:
                    raise ValueError(f"Blocked executable: {token}")
                expect_executable = False
        return command

    def _shell_argv(self, command: str) -> list[str]:
        """校验后包成 ``sh -c``，保留管道、重定向和 && 的语义。"""
        return ["/bin/sh", "-c", self._validate_command(command)]

    def _exec_run_shell(self, command: str, timeout: int = 120) -> str:
        """Execute a shell command with timeout."""
        argv = self._shell_argv(command)
        result = self.backend.run_command(argv=argv, timeout=timeout)
        return json.dumps(result)

    def _exec_launch_experiment(self, command: str, log_file: str, gpu: str = None) -> str:
        """Launch experiment via nohup."""
        env = {}
        if gpu:
            env["CUDA_VISIBLE_DEVICES"] = gpu

        argv = self._shell_argv(command)
        result = self.backend.launch_command(
            argv=argv,
            log_file=self._normalize_path(log_file),
            env=env,
        )
        return json.dumps(result)

    def _exec_enqueue_experiment(
        self,
        command: str,
        log_file: str,
        result_file: str,
        name: str = "",
        hypothesis: str = "",
        success_criteria: str = "",
        gpu: str = None,
    ) -> str:
        """Append a run to the persistent training queue (no process started yet)."""
        if self.queue is None:
            return json.dumps({"error": "training queue is disabled in this project"})
        item = self.queue.add(
            name=name,
            command=command,
            log_file=self._normalize_path(log_file),
            result_file=self._normalize_path(result_file),
            hypothesis=hypothesis,
            success_criteria=success_criteria,
            gpu=gpu,
        )
        if item is None:
            return json.dumps(
                {"status": "ignored", "reason": "duplicate command or queue is full"}
            )
        return json.dumps(
            {"status": "queued", "id": item["id"], "name": item["name"]},
            ensure_ascii=False,
        )

    def _exec_write_file(self, path: str, content: str) -> str:
        """Write file with protection check."""
        normalized = self._normalize_path(path)
        if normalized.split("/")[-1] in self._protected_files:
            return json.dumps({"error": f"Cannot overwrite protected file: {path}"})

        result = self.backend.write_file(normalized, content)
        return json.dumps(result)

    def _exec_read_file(self, path: str, start_line: int = None, end_line: int = None) -> str:
        """Read file contents, optionally a 1-indexed inclusive line range."""
        normalized = self._normalize_path(path)
        if start_line is not None or end_line is not None:
            content = self.backend.read_file_range(
                normalized,
                start_line=int(start_line) if start_line is not None else 1,
                end_line=int(end_line) if end_line is not None else None,
            )
            return content[:20000]  # Ranged reads get a larger cap
        content = self.backend.read_file(normalized)
        return content[:10000]  # Cap at 10K chars

    def _exec_list_files(self, path: str = ".") -> str:
        """List directory contents."""
        files = self.backend.list_files(self._normalize_path(path))
        return json.dumps({"files": files[:100]})  # Cap at 100 entries

    def _exec_list_tree(self, path: str = ".", max_depth: int = 3, max_entries: int = 300) -> str:
        """List a depth-limited recursive directory tree."""
        entries = self.backend.list_tree(
            self._normalize_path(path),
            max_depth=int(max_depth),
            max_entries=int(max_entries),
        )
        return json.dumps({"tree": entries, "count": len(entries)})

    def _exec_search_code(self, pattern: str, path: str = ".", max_results: int = 50,
                          ignore_case: bool = False) -> str:
        """Grep file contents for a regex across the workspace."""
        hits = self.backend.grep_files(
            pattern,
            self._normalize_path(path),
            max_results=int(max_results),
            ignore_case=bool(ignore_case),
        )
        return json.dumps({"matches": hits, "count": len(hits)})

    def _exec_search_papers(self, query: str, limit: int = 10, year: str = None) -> str:
        """Search Semantic Scholar."""
        import urllib.request
        import urllib.parse

        limit = max(1, int(limit))  # tolerate string limits from the text tool-call protocol
        params = {"query": query, "limit": limit, "fields": "title,year,authors,abstract,citationCount,url"}
        if year:
            params["year"] = year

        url = f"https://api.semanticscholar.org/graph/v1/paper/search?{urllib.parse.urlencode(params)}"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AutoResearcher/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read())
                papers = data.get("data", [])
                return json.dumps({"papers": papers[:limit]}, indent=2)
        except Exception as e:
            return json.dumps({"error": f"Search failed: {str(e)}"})

    def _exec_search_arxiv(self, query: str, limit: int = 10, category: str = None) -> str:
        """Search arXiv's Atom API for the latest preprints."""
        import urllib.request
        import urllib.parse
        import xml.etree.ElementTree as ET

        limit = max(1, int(limit))  # tolerate string limits from the text tool-call protocol
        search_query = f"all:{query}"
        if category:
            search_query = f"cat:{category} AND ({search_query})"
        params = {
            "search_query": search_query,
            "start": 0,
            "max_results": max(1, int(limit)),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        url = f"http://export.arxiv.org/api/query?{urllib.parse.urlencode(params)}"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AutoResearcher/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                root = ET.fromstring(resp.read())
        except Exception as e:
            return json.dumps({"error": f"arXiv search failed: {str(e)}"})

        ns = {"a": "http://www.w3.org/2005/Atom"}
        papers = []
        for entry in root.findall("a:entry", ns):
            arxiv_url = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
            arxiv_id = arxiv_url.rsplit("/", 1)[-1]
            papers.append({
                "arxiv_id": arxiv_id,
                "title": " ".join((entry.findtext("a:title", default="", namespaces=ns) or "").split()),
                "published": (entry.findtext("a:published", default="", namespaces=ns) or "").strip(),
                "authors": [
                    (a.findtext("a:name", default="", namespaces=ns) or "").strip()
                    for a in entry.findall("a:author", ns)
                ],
                "abstract": " ".join((entry.findtext("a:summary", default="", namespaces=ns) or "").split()),
                "url": arxiv_url,
            })
        return json.dumps({"papers": papers[:limit]}, indent=2)

    def _exec_get_paper(self, paper_id: str, include_references: bool = True,
                        include_citations: bool = True) -> str:
        """Fetch one paper's details (incl. references/citations) from Semantic Scholar."""
        import urllib.request
        import urllib.parse

        if not paper_id or not str(paper_id).strip():
            return json.dumps({"error": "paper_id cannot be empty"})

        fields = ["title", "year", "authors", "abstract", "citationCount", "venue", "url"]
        if include_references:
            fields.append("references.title")
            fields.append("references.year")
            fields.append("references.externalIds")
        if include_citations:
            fields.append("citations.title")
            fields.append("citations.year")
            fields.append("citations.externalIds")

        quoted = urllib.parse.quote(str(paper_id).strip(), safe=":/")
        url = (
            f"https://api.semanticscholar.org/graph/v1/paper/{quoted}"
            f"?{urllib.parse.urlencode({'fields': ','.join(fields)})}"
        )

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AutoResearcher/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read())
        except Exception as e:
            return json.dumps({"error": f"get_paper failed: {str(e)}"})

        # Trim reference/citation lists so the result stays token-friendly.
        for key in ("references", "citations"):
            if isinstance(data.get(key), list):
                data[key] = data[key][:25]
        return json.dumps(data, indent=2)

    def _exec_log_memory(self, type: str, entry: str) -> str:
        """Log to memory (delegated to MemoryManager)."""
        return json.dumps({"status": "logged", "type": type, "entry": entry[:200]})
