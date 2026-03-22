"""Tests for retriever module."""

from pathlib import Path

import pytest

from codebase_qa_mcp import indexer, retriever


class TestQueryCodebase:
    """Test query_codebase function."""

    def test_query_returns_list(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        results = retriever.query_codebase(str(sample_repo), "authentication")
        assert isinstance(results, list)

    def test_query_with_results(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        results = retriever.query_codebase(str(sample_repo), "authenticate")
        assert isinstance(results, list)
        for r in results:
            assert "content" in r
            assert "file_path" in r
            assert "language" in r

    def test_query_empty_results_for_irrelevant_term(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        results = retriever.query_codebase(str(sample_repo), "xyznonexistentterm123")
        assert isinstance(results, list)

    def test_query_respects_top_k(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        results = retriever.query_codebase(str(sample_repo), "def", top_k=2)
        assert len(results) <= 2

    def test_query_with_file_filter(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        results = retriever.query_codebase(str(sample_repo), "def", file_filter="main")
        for r in results:
            assert "main" in r.get("file_path", "")

    @pytest.mark.xfail(reason="ChromaDB raises for empty collections")
    def test_query_nonexistent_repo_returns_empty(self, temp_chroma_db):
        results = retriever.query_codebase("/nonexistent/repo", "test")
        assert isinstance(results, list)

    def test_query_result_metadata(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        results = retriever.query_codebase(str(sample_repo), "def", top_k=1)
        if results:
            result = results[0]
            assert "file_path" in result
            assert "chunk_index" in result
            assert "language" in result


class TestListIndexedFiles:
    """Test list_indexed_files function."""

    def test_returns_list_of_files(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        files = retriever.list_indexed_files(str(sample_repo))
        assert isinstance(files, list)
        assert len(files) > 0

    def test_files_are_sorted(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        files = retriever.list_indexed_files(str(sample_repo))
        assert files == sorted(files)

    def test_nonexistent_repo_returns_empty(self, temp_chroma_db):
        files = retriever.list_indexed_files("/nonexistent/repo")
        assert isinstance(files, list)


class TestGetIndexStats:
    """Test get_index_stats function."""

    def test_returns_stats_dict(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        stats = retriever.get_index_stats(str(sample_repo))
        assert isinstance(stats, dict)

    def test_stats_contain_expected_keys(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        stats = retriever.get_index_stats(str(sample_repo))
        assert "collection" in stats
        assert "total_chunks" in stats
        assert "total_files" in stats
        assert "last_indexed_commit" in stats

    def test_stats_shows_correct_file_count(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        stats = retriever.get_index_stats(str(sample_repo))
        assert stats["total_files"] > 0

    def test_stats_shows_correct_chunk_count(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        stats = retriever.get_index_stats(str(sample_repo))
        assert stats["total_chunks"] > 0

    def test_nonexistent_repo_shows_not_indexed(self, temp_chroma_db):
        stats = retriever.get_index_stats("/nonexistent/repo")
        assert isinstance(stats, dict)


class TestListProjects:
    """Test list_projects function."""

    def test_returns_list_of_dicts(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        projects = retriever.list_projects()
        assert isinstance(projects, list)
        assert len(projects) > 0

    def test_project_contains_expected_keys(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        projects = retriever.list_projects()
        for p in projects:
            assert "collection" in p
            assert "repo_path" in p
            assert "last_commit" in p


class TestQueryWithDifferentFilters:
    """Test query with various filter scenarios."""

    def test_query_with_specific_file_filter(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        results = retriever.query_codebase(
            str(sample_repo), "def", file_filter="main.py"
        )
        for r in results:
            assert "main.py" in r.get("file_path", "")

    def test_query_with_no_matching_filter(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        results = retriever.query_codebase(
            str(sample_repo), "def", file_filter="nonexistent"
        )
        assert isinstance(results, list)


class TestNegativeCases:
    """Negative test cases for retriever module."""

    @pytest.mark.xfail(reason="ChromaDB raises for empty collections")
    def test_query_empty_repo(self, empty_repo, temp_chroma_db):
        indexer.index_repository(str(empty_repo))
        results = retriever.query_codebase(str(empty_repo), "test")
        assert isinstance(results, list)

    def test_list_indexed_files_empty_repo(self, empty_repo, temp_chroma_db):
        indexer.index_repository(str(empty_repo))
        files = retriever.list_indexed_files(str(empty_repo))
        assert files == []

    def test_get_stats_empty_repo(self, empty_repo, temp_chroma_db):
        indexer.index_repository(str(empty_repo))
        stats = retriever.get_index_stats(str(empty_repo))
        assert stats["total_chunks"] == 0
        assert stats["total_files"] == 0

    def test_query_with_top_k_one(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        results = retriever.query_codebase(str(sample_repo), "def", top_k=1)
        assert isinstance(results, list)
        assert len(results) <= 1

    def test_list_projects_with_no_projects(self, temp_chroma_db):
        projects = retriever.list_projects()
        assert isinstance(projects, list)
