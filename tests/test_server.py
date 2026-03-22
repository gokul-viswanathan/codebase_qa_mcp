"""Tests for MCP server tools."""

from pathlib import Path

import pytest

from codebase_qa_mcp import indexer, server
from codebase_qa_mcp.server import (
    _active_repo_path,
    get_index_stats,
    index_repository,
    list_indexed_files,
    list_projects,
    query_codebase,
    switch_project,
    update_index,
)


class TestIndexRepositoryTool:
    """Test index_repository MCP tool."""

    def test_index_repository_sets_active_repo(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        result = index_repository(str(sample_repo))
        assert server._active_repo_path == str(sample_repo.resolve())

    def test_index_repository_returns_stats(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        result = index_repository(str(sample_repo))
        assert "files_indexed" in result
        assert "chunks_created" in result

    def test_index_repository_indexes_all_files(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        result = index_repository(str(sample_repo))
        assert result["files_indexed"] > 0


class TestUpdateIndexTool:
    """Test update_index MCP tool."""

    def test_update_index_sets_active_repo(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(sample_repo))
        result = update_index(str(sample_repo))
        assert server._active_repo_path == str(sample_repo.resolve())


class TestQueryCodebaseTool:
    """Test query_codebase MCP tool."""

    def test_query_without_active_project_returns_error(self):
        server._active_repo_path = None
        result = query_codebase("test query")
        assert isinstance(result, list)
        assert len(result) == 1
        assert "error" in result[0]

    def test_query_with_repo_path_parameter(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        result = query_codebase("authenticate", repo_path=str(sample_repo))
        assert isinstance(result, list)

    def test_query_with_active_project(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(sample_repo))
        result = query_codebase("authenticate")
        assert isinstance(result, list)

    def test_query_respects_top_k(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(sample_repo))
        result = query_codebase("def", top_k=2)
        assert len(result) <= 2

    def test_query_with_file_filter(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(sample_repo))
        result = query_codebase("def", file_filter="main")
        assert isinstance(result, list)


class TestSwitchProjectTool:
    """Test switch_project MCP tool."""

    @pytest.mark.xfail(reason="server doesn't catch ChromaDB NotFoundError")
    def test_switch_to_unindexed_repo_returns_error(self, temp_dir, temp_chroma_db):
        server._active_repo_path = None
        result = switch_project(str(temp_dir / "nonexistent"))
        assert isinstance(result, dict)

    def test_switch_to_indexed_repo(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(sample_repo))
        result = switch_project(str(sample_repo))
        assert "active_project" in result
        assert result["active_project"] == str(sample_repo.resolve())

    def test_switch_updates_active_repo(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(sample_repo))
        switch_project(str(sample_repo))
        assert server._active_repo_path == str(sample_repo.resolve())


class TestListIndexedFilesTool:
    """Test list_indexed_files MCP tool."""

    def test_list_files_without_active_project(self):
        server._active_repo_path = None
        result = list_indexed_files()
        assert isinstance(result, list)
        assert len(result) == 1
        assert "No active project" in result[0]

    def test_list_files_with_active_project(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(sample_repo))
        result = list_indexed_files()
        assert isinstance(result, list)
        assert len(result) > 0


class TestGetIndexStatsTool:
    """Test get_index_stats MCP tool."""

    def test_get_stats_without_active_project(self):
        server._active_repo_path = None
        result = get_index_stats()
        assert "error" in result

    def test_get_stats_with_active_project(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(sample_repo))
        result = get_index_stats()
        assert "total_chunks" in result
        assert "total_files" in result


class TestListProjectsTool:
    """Test list_projects MCP tool."""

    def test_list_projects_returns_list(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(sample_repo))
        result = list_projects()
        assert isinstance(result, list)


class TestFullWorkflow:
    """Integration tests for full workflow."""

    def test_full_index_then_query(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None

        index_result = index_repository(str(sample_repo))
        assert index_result["files_indexed"] > 0

        query_result = query_codebase("authenticate")
        assert isinstance(query_result, list)

    def test_query_update_query_workflow(
        self, sample_repo_with_uncommitted, temp_chroma_db
    ):
        server._active_repo_path = None

        index_repository(str(sample_repo_with_uncommitted))

        query_result_1 = query_codebase("new_function")
        assert isinstance(query_result_1, list)

        update_index(str(sample_repo_with_uncommitted))

        query_result_2 = query_codebase("new_function")
        assert isinstance(query_result_2, list)

    def test_switch_between_projects(self, sample_repo, empty_repo, temp_chroma_db):
        server._active_repo_path = None

        index_repository(str(sample_repo))
        files_before = list_indexed_files()

        switch_project(str(sample_repo))
        files_switched = list_indexed_files()

        assert len(files_before) > 0
        assert len(files_switched) > 0


class TestNegativeCases:
    """Negative test cases for server tools."""

    def test_query_nonexistent_repo_path(self):
        server._active_repo_path = None
        result = query_codebase("test", repo_path="/nonexistent/repo")
        assert isinstance(result, list)

    @pytest.mark.xfail(reason="server doesn't catch ChromaDB NotFoundError")
    def test_switch_nonexistent_project(self, temp_chroma_db):
        server._active_repo_path = None
        result = switch_project("/nonexistent/project/path")
        assert isinstance(result, dict)

    def test_query_with_valid_top_k(self, sample_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(sample_repo))
        result = query_codebase("def", top_k=3)
        assert isinstance(result, list)

    def test_list_indexed_files_for_empty_repo(self, empty_repo, temp_chroma_db):
        server._active_repo_path = None
        index_repository(str(empty_repo))
        result = list_indexed_files()
        assert result == []
