"""Verified historical parent graphs and exact label-to-node mappings."""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, TypeAlias

from gnn.change_labels import (
    FunctionChangeLabel,
    FunctionLabelResult,
    FunctionSourceProvenance,
    LabelValue,
    generate_function_labels,
)
from gnn.commit_diff import GitHistoryError
from ingestion.pipeline import RepositoryAnalysisError, analyze_commit
from ingestion.repository_loader import (
    RepositoryLoadError,
    UnreadableFileError,
    UnsupportedSubmoduleError,
    UnsupportedSymbolicLinkError,
    load_commit_snapshot,
)
from knowledge_graph.entity_ids import node_uid, validate_repository_name
from knowledge_graph.model import GraphNode, GraphSnapshot
from knowledge_graph.normalization import build_snapshot
from knowledge_graph.schema import ENTITY_LABELS

UnavailableReason = Literal[
    "target_commit_unavailable",
    "root_commit_has_no_parent",
    "merge_commit_unsupported",
    "label_generation_failed",
    "parent_snapshot_unavailable",
    "missing_blob",
    "unsupported_symlink",
    "unsupported_submodule",
    "parent_tree_verification_failed",
    "parent_tree_mismatch",
    "incomplete_source_coverage",
    "parent_analysis_failed",
    "parent_graph_build_failed",
    "processing_error",
]

MappingStatus = Literal[
    "mapped",
    "target_only",
    "ambiguous",
    "missing_parent_node",
    "identity_mismatch",
    "missing_provenance",
    "no_parent_snapshot",
    "unavailable_parent_snapshot",
]


@dataclass(frozen=True)
class SnapshotProvenance:
    """Git identities used to produce or reject one historical parent graph."""

    repository_root: str
    git_common_dir: str
    target_commit_reference: str
    target_commit_sha: str | None
    target_parent_shas: tuple[str, ...]
    parent_commit_sha: str | None
    parent_tree_oid: str | None


@dataclass(frozen=True)
class LabelNodeMapping:
    """A label's explicit mapping disposition against one parent graph."""

    function_entity_id: str
    function_revision_hash: str
    change_category: str
    original_label: LabelValue
    mapped_label: LabelValue
    status: MappingStatus
    parent_node_uid: str | None
    candidate_node_uids: tuple[str, ...]
    details: str


@dataclass(frozen=True)
class HistoricalParentSnapshot:
    """A target commit, its verified first-parent graph, and separate labels."""

    target_commit_sha: str
    parent_commit_sha: str
    parent_tree_oid: str
    graph_snapshot: GraphSnapshot
    labels: FunctionLabelResult
    label_mappings: tuple[LabelNodeMapping, ...]
    provenance: SnapshotProvenance
    cache_hit: bool


@dataclass(frozen=True)
class UnavailableParentSnapshot:
    """A target that has no safe parent graph, with explicit failure provenance."""

    target_commit_reference: str
    target_commit_sha: str | None
    parent_commit_sha: str | None
    reason: UnavailableReason
    details: str
    provenance: SnapshotProvenance
    cause_type: str | None = None
    source_path: str | None = None
    object_oid: str | None = None
    incomplete_paths: tuple[str, ...] = ()
    labels: FunctionLabelResult | None = None
    label_mappings: tuple[LabelNodeMapping, ...] = ()


HistoricalParentResult: TypeAlias = (
    HistoricalParentSnapshot | UnavailableParentSnapshot
)


def _git_output(repository: Path, *arguments: str) -> bytes:
    command = ("git", "-C", str(repository), *arguments)
    try:
        result = subprocess.run(command, capture_output=True, check=False)
    except OSError as error:
        raise GitHistoryError(f"Could not start Git: {error}") from error
    if result.returncode != 0:
        details = result.stderr.decode("utf-8", errors="replace").strip()
        if not details:
            details = f"exited with status {result.returncode}"
        raise GitHistoryError(
            f"git {' '.join(arguments[:2])} failed: {details}"
        )
    return result.stdout


def _resolve_commit(
    repository: Path, reference: str
) -> tuple[str, tuple[str, ...]]:
    if not isinstance(reference, str) or not reference.strip() or "\0" in reference:
        raise GitHistoryError("Commit reference must be a non-empty Git revision.")
    commit_sha = (
        _git_output(
            repository,
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{reference}^{{commit}}",
        )
        .decode("ascii", errors="strict")
        .strip()
    )
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit_sha):
        raise GitHistoryError("Git did not resolve a full commit object ID.")
    metadata = _git_output(
        repository,
        "show",
        "-s",
        "--format=%H%x00%P",
        commit_sha,
    ).rstrip(b"\r\n")
    fields = metadata.split(b"\0", 1)
    if len(fields) != 2:
        raise GitHistoryError("Git returned malformed commit parent metadata.")
    resolved_sha = fields[0].decode("ascii", errors="strict")
    if resolved_sha != commit_sha:
        raise GitHistoryError(
            f"Git returned commit {resolved_sha}, expected {commit_sha}."
        )
    parents = tuple(fields[1].decode("ascii", errors="strict").split())
    if any(
        not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha)
        for sha in parents
    ):
        raise GitHistoryError("Git returned an invalid parent commit object ID.")
    return commit_sha, parents


def _resolve_tree_oid(repository: Path, commit_sha: str) -> str:
    tree_oid = (
        _git_output(
            repository,
            "rev-parse",
            "--verify",
            "--end-of-options",
            f"{commit_sha}^{{tree}}",
        )
        .decode("ascii", errors="strict")
        .strip()
    )
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", tree_oid):
        raise GitHistoryError("Git did not return a full root-tree object ID.")
    return tree_oid


def _normalized_path(path: str) -> str:
    return path.replace("\\", "/")


def _check_node_identity(
    node: GraphNode | None,
    *,
    repository: str,
    graph: GraphSnapshot,
    provenance: FunctionSourceProvenance,
) -> tuple[str | None, str | None]:
    entity_id = provenance.entity_id
    if not entity_id:
        return None, "Function provenance has no stable entity ID."
    uid = node_uid(repository, entity_id)
    if node is None:
        return None, f"Parent graph has no node for entity ID {entity_id!r}."
    if graph.repository != repository:
        return None, "Parent graph repository does not match the label repository."

    expected_label = ENTITY_LABELS.get(provenance.function_type)
    expected_properties = {
        "file_path": _normalized_path(provenance.file_path),
        "language": provenance.language,
        "kind": provenance.kind,
        "qualified_name": provenance.qualified_name,
    }
    mismatches = []
    if expected_label is None or node.label != expected_label:
        mismatches.append("entity kind")
    for key, expected in expected_properties.items():
        actual = node.properties.get(key)
        if not isinstance(expected, str) or actual != expected:
            mismatches.append(key)

    source_hash = node.properties.get("source_hash")
    if source_hash != hashlib.sha256(provenance.source_range).hexdigest():
        mismatches.append("source hash")

    parameter_count = node.properties.get("parameter_count")
    if (
        not isinstance(parameter_count, int)
        or parameter_count != len(provenance.signature)
    ):
        mismatches.append("parameter count")

    if mismatches:
        return None, "Parent node identity metadata disagrees on " + ", ".join(
            sorted(set(mismatches))
        ) + "."
    return uid, None


def _mapping_for_label(
    label: FunctionChangeLabel,
    *,
    target_sha: str,
    parent_sha: str,
    repository: str,
    graph: GraphSnapshot | None,
    unavailable_status: Literal["no_parent_snapshot", "unavailable_parent_snapshot"]
    | None = None,
) -> LabelNodeMapping:
    details = ""
    status: MappingStatus
    parent_uid: str | None = None
    candidates: tuple[str, ...] = ()

    if unavailable_status is not None:
        status = unavailable_status
        details = (
            "No verified parent graph is available for this target commit."
        )
    elif (
        label.commit_hash != target_sha
        or label.parent_hash != parent_sha
        or (
            label.function_provenance is not None
            and (
                label.function_provenance.entity_id != label.function_entity_id
                or label.function_provenance.revision_hash
                != label.function_revision_hash
                or label.function_provenance.revision_hash
                not in {parent_sha, target_sha}
            )
        )
        or (
            label.parent_provenance is not None
            and label.parent_provenance.revision_hash != parent_sha
        )
        or (
            label.target_provenance is not None
            and label.target_provenance.revision_hash != target_sha
        )
        or graph is None
        or graph.commit_hash != parent_sha
        or graph.snapshot_id != f"commit:{parent_sha}"
        or graph.snapshot_kind != "committed"
    ):
        status = "identity_mismatch"
        details = "Label or graph snapshot metadata does not match the verified commits."
    elif label.match_status == "ambiguous":
        status = "ambiguous"
        candidate_uids = []
        graph_nodes = {node.uid: node for node in graph.nodes}
        candidate_details = []
        for candidate in label.match_candidates:
            provenance = candidate.function_provenance
            if candidate.revision_side != "parent" or provenance is None:
                continue
            if provenance.revision_hash != parent_sha:
                candidate_details.append(
                    "Candidate parent provenance has a different revision SHA."
                )
                continue
            uid, mismatch = _check_node_identity(
                graph_nodes.get(node_uid(repository, provenance.entity_id)),
                repository=repository,
                graph=graph,
                provenance=provenance,
            )
            if uid is not None:
                candidate_uids.append(uid)
            elif mismatch:
                candidate_details.append(mismatch)
        candidates = tuple(sorted(set(candidate_uids)))
        details = "Ambiguous function identity remains unmapped."
        if candidate_details:
            details += " " + " ".join(sorted(set(candidate_details)))
    elif label.parent_provenance is not None:
        provenance = label.parent_provenance
        if provenance.revision_hash != parent_sha:
            status = "identity_mismatch"
            details = "Parent function provenance has a different revision SHA."
        else:
            graph_nodes = {node.uid: node for node in graph.nodes}
            parent_uid, mismatch = _check_node_identity(
                graph_nodes.get(node_uid(repository, provenance.entity_id)),
                repository=repository,
                graph=graph,
                provenance=provenance,
            )
            if mismatch is not None:
                status = (
                    "missing_parent_node"
                    if "has no node" in mismatch
                    else "identity_mismatch"
                )
                details = mismatch
                parent_uid = None
            else:
                status = "mapped"
                details = "Matched by stable entity ID and verified node metadata."
    elif label.target_provenance is not None:
        if (
            label.target_provenance.revision_hash != target_sha
            or label.target_provenance.entity_id != label.function_entity_id
            or label.target_provenance.revision_hash
            != label.function_revision_hash
        ):
            status = "identity_mismatch"
            details = "Target function provenance disagrees with label identity."
        else:
            status = "target_only"
            details = "Function has no parent-side entity; no parent node was fabricated."
    else:
        status = "missing_provenance"
        details = "Label has no parent- or target-side function provenance."

    mapped_label: LabelValue = label.label if status == "mapped" else "unknown"
    return LabelNodeMapping(
        function_entity_id=label.function_entity_id,
        function_revision_hash=label.function_revision_hash,
        change_category=label.change_category,
        original_label=label.label,
        mapped_label=mapped_label,
        status=status,
        parent_node_uid=parent_uid,
        candidate_node_uids=candidates,
        details=details,
    )


class HistoricalParentSnapshotBuilder:
    """Build verified parent graphs and mappings without using the worktree."""

    def __init__(
        self,
        repository_path: str | Path,
        *,
        repository: str | None = None,
        analysis_config_id: str = "ripple-graph-v1",
    ) -> None:
        source_path = Path(repository_path)
        root = Path(
            _git_output(source_path, "rev-parse", "--show-toplevel")
            .decode("utf-8", errors="strict")
            .strip()
        ).resolve()
        common_dir = Path(
            _git_output(root, "rev-parse", "--git-common-dir")
            .decode("utf-8", errors="strict")
            .strip()
        )
        if not common_dir.is_absolute():
            common_dir = root / common_dir
        if not isinstance(analysis_config_id, str) or not analysis_config_id:
            raise ValueError("analysis_config_id must be a non-empty string.")
        self.repository_path = root
        self.repository = validate_repository_name(repository or root.name)
        self.analysis_config_id = analysis_config_id
        self._git_common_dir = str(common_dir.resolve())
        self._graph_cache: dict[tuple[str, ...], GraphSnapshot] = {}

    def _provenance(
        self,
        target_reference: str,
        target_sha: str | None,
        parents: tuple[str, ...] = (),
        parent_sha: str | None = None,
        parent_tree_oid: str | None = None,
    ) -> SnapshotProvenance:
        return SnapshotProvenance(
            repository_root=str(self.repository_path),
            git_common_dir=self._git_common_dir,
            target_commit_reference=target_reference,
            target_commit_sha=target_sha,
            target_parent_shas=parents,
            parent_commit_sha=parent_sha,
            parent_tree_oid=parent_tree_oid,
        )

    def _unavailable(
        self,
        target_reference: str,
        reason: UnavailableReason,
        details: str,
        *,
        target_sha: str | None = None,
        parents: tuple[str, ...] = (),
        parent_sha: str | None = None,
        parent_tree_oid: str | None = None,
        error: Exception | None = None,
        incomplete_paths: tuple[str, ...] = (),
        labels: FunctionLabelResult | None = None,
        root_without_parent: bool = False,
    ) -> UnavailableParentSnapshot:
        mapping_status = (
            "no_parent_snapshot"
            if root_without_parent
            else "unavailable_parent_snapshot"
        )
        mappings = (
            tuple(
                _mapping_for_label(
                    label,
                    target_sha=target_sha or labels.commit.commit_hash,
                    parent_sha=parent_sha or "",
                    repository=self.repository,
                    graph=None,
                    unavailable_status=mapping_status,
                )
                for label in labels.labels
            )
            if labels is not None
            else ()
        )
        source_path: str | None = None
        object_oid: str | None = None
        if isinstance(
            error,
            (
                UnreadableFileError,
                UnsupportedSubmoduleError,
                UnsupportedSymbolicLinkError,
            ),
        ):
            source_path = error.path
        if isinstance(
            error, (UnsupportedSubmoduleError, UnsupportedSymbolicLinkError)
        ):
            object_oid = error.object_id
        elif isinstance(error, UnreadableFileError):
            object_match = re.search(
                r"\b(?:blob|object) ([0-9a-f]{40,64})\b", error.details
            )
            if object_match:
                object_oid = object_match.group(1)
        return UnavailableParentSnapshot(
            target_commit_reference=target_reference,
            target_commit_sha=target_sha,
            parent_commit_sha=parent_sha,
            reason=reason,
            details=details,
            provenance=self._provenance(
                target_reference,
                target_sha,
                parents,
                parent_sha,
                parent_tree_oid,
            ),
            cause_type=type(error).__name__ if error is not None else None,
            source_path=source_path,
            object_oid=object_oid,
            incomplete_paths=tuple(sorted(set(incomplete_paths))),
            labels=labels,
            label_mappings=mappings,
        )

    @staticmethod
    def _load_failure_reason(error: RepositoryLoadError) -> UnavailableReason:
        if isinstance(error, UnsupportedSymbolicLinkError):
            return "unsupported_symlink"
        if isinstance(error, UnsupportedSubmoduleError):
            return "unsupported_submodule"
        if isinstance(error, UnreadableFileError):
            if "missing from the committed object database" in error.details:
                return "missing_blob"
            return "parent_snapshot_unavailable"
        return "parent_snapshot_unavailable"

    def build(self, target_commit: str) -> HistoricalParentResult:
        """Build one result, returning unavailable states for known failures."""
        try:
            target_sha, parents = _resolve_commit(self.repository_path, target_commit)
        except (GitHistoryError, UnicodeError, ValueError) as error:
            return self._unavailable(
                target_commit,
                "target_commit_unavailable",
                str(error),
                error=error,
            )

        if not parents:
            try:
                labels = generate_function_labels(
                    str(self.repository_path), target_sha
                )
            except (GitHistoryError, ValueError) as error:
                return self._unavailable(
                    target_commit,
                    "root_commit_has_no_parent",
                    f"Root commit has no parent graph; label extraction also failed: {error}",
                    target_sha=target_sha,
                    labels=None,
                    error=error,
                    root_without_parent=True,
                )
            return self._unavailable(
                target_commit,
                "root_commit_has_no_parent",
                "Root commit has no parent commit, so no historical parent graph exists.",
                target_sha=target_sha,
                labels=labels,
                root_without_parent=True,
            )

        if len(parents) > 1:
            return self._unavailable(
                target_commit,
                "merge_commit_unsupported",
                "Merge commits are excluded; no parent is selected for graph input.",
                target_sha=target_sha,
                parents=parents,
            )

        parent_sha = parents[0]
        try:
            verified_parent = load_commit_snapshot(
                self.repository_path, parent_sha
            )
        except RepositoryLoadError as error:
            return self._unavailable(
                target_commit,
                self._load_failure_reason(error),
                str(error),
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
                error=error,
            )

        verification = verified_parent.verification
        if (
            verification is None
            or verified_parent.commit_hash != parent_sha
            or verification.commit_sha != parent_sha
        ):
            return self._unavailable(
                target_commit,
                "parent_tree_verification_failed",
                "Verified loader returned inconsistent parent commit metadata.",
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
            )
        try:
            git_tree_oid = _resolve_tree_oid(self.repository_path, parent_sha)
        except (GitHistoryError, UnicodeError, ValueError) as error:
            return self._unavailable(
                target_commit,
                "parent_tree_verification_failed",
                str(error),
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
                error=error,
            )
        if verification.root_tree_oid != git_tree_oid:
            return self._unavailable(
                target_commit,
                "parent_tree_mismatch",
                "Loader root-tree OID does not match Git's parent^{tree} OID.",
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
                parent_tree_oid=git_tree_oid,
            )

        try:
            labels = generate_function_labels(
                str(self.repository_path), target_sha
            )
        except (GitHistoryError, ValueError) as error:
            return self._unavailable(
                target_commit,
                "label_generation_failed",
                str(error),
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
                parent_tree_oid=git_tree_oid,
                error=error,
            )
        if (
            labels.commit.commit_hash != target_sha
            or labels.commit.parent_hash != parent_sha
        ):
            return self._unavailable(
                target_commit,
                "parent_tree_mismatch",
                "Commit diff parent metadata disagrees with the resolved target commit.",
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
                parent_tree_oid=git_tree_oid,
                labels=labels,
            )

        cache_key = (
            str(self.repository_path),
            self._git_common_dir,
            self.repository,
            git_tree_oid,
            self.analysis_config_id,
        )
        cached_graph = self._graph_cache.get(cache_key)
        if cached_graph is not None:
            graph = replace(
                cached_graph,
                commit_hash=parent_sha,
                snapshot_id=f"commit:{parent_sha}",
                snapshot_kind="committed",
                base_commit_hash=parent_sha,
            )
            return HistoricalParentSnapshot(
                target_commit_sha=target_sha,
                parent_commit_sha=parent_sha,
                parent_tree_oid=git_tree_oid,
                graph_snapshot=graph,
                labels=labels,
                label_mappings=self._map_labels(labels, graph, target_sha, parent_sha),
                provenance=self._provenance(
                    target_commit, target_sha, parents, parent_sha, git_tree_oid
                ),
                cache_hit=True,
            )

        try:
            analysis = analyze_commit(self.repository_path, parent_sha)
        except (RepositoryLoadError, RepositoryAnalysisError) as error:
            return self._unavailable(
                target_commit,
                "parent_analysis_failed",
                str(error),
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
                parent_tree_oid=git_tree_oid,
                error=error,
                labels=labels,
            )
        analysis_verification = analysis.snapshot_verification
        if (
            analysis.commit_hash != parent_sha
            or analysis.snapshot_kind != "committed"
            or analysis.snapshot_id != f"commit:{parent_sha}"
            or analysis_verification is None
            or analysis_verification.commit_sha != parent_sha
            or analysis_verification.root_tree_oid != git_tree_oid
        ):
            return self._unavailable(
                target_commit,
                "parent_tree_mismatch",
                "Analyzed snapshot metadata does not match the verified parent commit/tree.",
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
                parent_tree_oid=git_tree_oid,
                labels=labels,
            )
        if (
            analysis.incomplete_files
            or analysis_verification.completeness_status != "complete"
        ):
            incomplete_paths = analysis.incomplete_files
            details = []
            for item in analysis.files:
                if item.file_path not in incomplete_paths:
                    continue
                if item.failure:
                    reason = item.failure
                elif item.extraction_result is not None:
                    reason = repr(item.extraction_result.parse_status.errors)
                else:
                    reason = item.detection.category
                details.append(f"{item.file_path}: {reason}")
            return self._unavailable(
                target_commit,
                "incomplete_source_coverage",
                "Parent tree source coverage is incomplete."
                + (f" {'; '.join(details)}" if details else ""),
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
                parent_tree_oid=git_tree_oid,
                incomplete_paths=incomplete_paths,
                labels=labels,
            )

        try:
            graph = build_snapshot(analysis, self.repository)
        except (ValueError, TypeError) as error:
            return self._unavailable(
                target_commit,
                "parent_graph_build_failed",
                str(error),
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
                parent_tree_oid=git_tree_oid,
                error=error,
                labels=labels,
            )
        if (
            graph.commit_hash != parent_sha
            or graph.snapshot_id != f"commit:{parent_sha}"
            or graph.snapshot_kind != "committed"
            or graph.base_commit_hash != parent_sha
        ):
            return self._unavailable(
                target_commit,
                "parent_tree_mismatch",
                "Graph builder returned a snapshot with non-parent identity metadata.",
                target_sha=target_sha,
                parents=parents,
                parent_sha=parent_sha,
                parent_tree_oid=git_tree_oid,
                labels=labels,
            )
        self._graph_cache[cache_key] = graph
        return HistoricalParentSnapshot(
            target_commit_sha=target_sha,
            parent_commit_sha=parent_sha,
            parent_tree_oid=git_tree_oid,
            graph_snapshot=graph,
            labels=labels,
            label_mappings=self._map_labels(labels, graph, target_sha, parent_sha),
            provenance=self._provenance(
                target_commit, target_sha, parents, parent_sha, git_tree_oid
            ),
            cache_hit=False,
        )

    def build_many(
        self, target_commits: Iterable[str]
    ) -> tuple[HistoricalParentResult, ...]:
        """Process each target independently so one failure cannot stop a batch."""
        results: list[HistoricalParentResult] = []
        for target_commit in target_commits:
            try:
                results.append(self.build(target_commit))
            except Exception as error:
                results.append(
                    self._unavailable(
                        target_commit,
                        "processing_error",
                        f"{type(error).__name__}: {error}",
                        error=error,
                    )
                )
        return tuple(results)

    def _map_labels(
        self,
        labels: FunctionLabelResult,
        graph: GraphSnapshot,
        target_sha: str,
        parent_sha: str,
    ) -> tuple[LabelNodeMapping, ...]:
        return tuple(
            _mapping_for_label(
                label,
                target_sha=target_sha,
                parent_sha=parent_sha,
                repository=self.repository,
                graph=graph,
            )
            for label in labels.labels
        )


def build_historical_parent_snapshots(
    repository_path: str | Path,
    target_commits: Iterable[str],
    *,
    repository: str | None = None,
    analysis_config_id: str = "ripple-graph-v1",
) -> tuple[HistoricalParentResult, ...]:
    """Build an isolated batch with a tree-keyed in-memory graph cache."""
    return HistoricalParentSnapshotBuilder(
        repository_path,
        repository=repository,
        analysis_config_id=analysis_config_id,
    ).build_many(target_commits)
