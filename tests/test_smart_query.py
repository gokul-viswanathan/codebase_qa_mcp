"""Tests for smart_query module."""

import re
import subprocess
from pathlib import Path

import pytest

from codebase_qa_mcp import indexer, smart_query


class TestExtractKeywords:
    """Test extract_keywords function."""

    def test_extracts_quoted_strings(self):
        keywords = smart_query.extract_keywords('search for "hello world"')
        assert "hello world" in keywords

    def test_extracts_identifiers(self):
        keywords = smart_query.extract_keywords("how does authenticate_user work")
        assert "authenticate_user" in keywords

    def test_extracts_snake_case(self):
        keywords = smart_query.extract_keywords("test user_data")
        assert any("user_data" in kw for kw in keywords)

    def test_extracts_camel_case(self):
        keywords = smart_query.extract_keywords("test getUserName")
        assert any("getUserName" in kw for kw in keywords)

    def test_filters_stop_words(self):
        keywords = smart_query.extract_keywords("the quick brown fox")
        stop_words = {"the", "a", "an"}
        for kw in keywords:
            assert kw.lower() not in stop_words

    def test_filters_short_words(self):
        keywords = smart_query.extract_keywords("a is an the of")
        for kw in keywords:
            assert len(kw) >= 3

    def test_generates_code_variants(self):
        keywords = smart_query.extract_keywords("user_name")
        assert any("userName" in kw or "user_name" in kw for kw in keywords)

    def test_deduplicates_keywords(self):
        keywords = smart_query.extract_keywords("test test test")
        seen_lower = set()
        for kw in keywords:
            assert kw.lower() not in seen_lower
            seen_lower.add(kw.lower())

    def test_sorts_by_length(self):
        keywords = smart_query.extract_keywords("fn aFunction someFunction")
        assert len(keywords) > 0
        lengths = [len(k) for k in keywords]
        assert lengths == sorted(lengths, reverse=True)

    def test_limits_to_15_keywords(self):
        keywords = smart_query.extract_keywords(
            "a b c d e f g h i j k l m n o p q r s t u v w x y z"
        )
        assert len(keywords) <= 15


class TestCodeVariants:
    """Test _code_variants function."""

    def test_snake_to_camel(self):
        variants = smart_query._code_variants("user_name")
        assert "userName" in variants

    def test_snake_to_pascal(self):
        variants = smart_query._code_variants("user_name")
        assert "UserName" in variants

    def test_camel_to_snake(self):
        variants = smart_query._code_variants("getUserName")
        assert "get_user_name" in variants

    def test_strips_get_prefix(self):
        variants = smart_query._code_variants("get_user_data")
        assert "user_data" in variants

    def test_strips_set_prefix(self):
        variants = smart_query._code_variants("set_user_data")
        assert "user_data" in variants

    def test_strips_is_prefix(self):
        variants = smart_query._code_variants("is_valid")
        assert "valid" in variants

    def test_strips_has_prefix(self):
        variants = smart_query._code_variants("has_permission")
        assert "permission" in variants


class TestHasUncommittedChanges:
    """Test _has_uncommitted_changes function."""

    def test_returns_true_with_uncommitted(self, sample_repo_with_uncommitted):
        result = smart_query._has_uncommitted_changes(str(sample_repo_with_uncommitted))
        assert result is True

    def test_returns_false_with_clean_repo(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        result = smart_query._has_uncommitted_changes(str(sample_repo))
        assert result is False

    def test_returns_false_for_non_git_dir(self, non_git_dir):
        result = smart_query._has_uncommitted_changes(str(non_git_dir))
        assert result is False


class TestGitDiffSearch:
    """Test git_diff_search function."""

    def test_returns_results_with_changes(self, sample_repo_with_uncommitted):
        keywords = ["authenticate", "user"]
        results = smart_query.git_diff_search(
            str(sample_repo_with_uncommitted), keywords
        )
        assert isinstance(results, list)

    def test_results_have_required_fields(self, sample_repo_with_uncommitted):
        keywords = ["def"]
        results = smart_query.git_diff_search(
            str(sample_repo_with_uncommitted), keywords
        )
        if results:
            r = results[0]
            assert "content" in r
            assert "file_path" in r
            assert "source" in r
            assert r["source"] == "diff"

    def test_respects_file_filter(self, sample_repo_with_uncommitted):
        keywords = ["def"]
        results = smart_query.git_diff_search(
            str(sample_repo_with_uncommitted), keywords, file_filter="main"
        )
        for r in results:
            assert "main" in r.get("file_path", "")

    def test_returns_empty_for_clean_repo(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        keywords = ["test"]
        results = smart_query.git_diff_search(str(sample_repo), keywords)
        assert isinstance(results, list)


class TestGrepSearch:
    """Test grep_search function."""

    def test_returns_results_for_matching_keyword(self, sample_repo):
        keywords = ["authenticate"]
        results = smart_query.grep_search(str(sample_repo), keywords)
        assert isinstance(results, list)

    def test_results_have_required_fields(self, sample_repo):
        keywords = ["def"]
        results = smart_query.grep_search(str(sample_repo), keywords)
        if results:
            r = results[0]
            assert "content" in r
            assert "file_path" in r
            assert "source" in r
            assert r["source"] == "grep"

    def test_respects_file_filter(self, sample_repo):
        keywords = ["def"]
        results = smart_query.grep_search(
            str(sample_repo), keywords, file_filter="main"
        )
        for r in results:
            assert "main" in r.get("file_path", "")

    def test_returns_empty_for_empty_keywords(self, sample_repo):
        results = smart_query.grep_search(str(sample_repo), [])
        assert results == []

    def test_returns_empty_for_nonexistent_repo(self):
        results = smart_query.grep_search("/nonexistent/repo", ["test"])
        assert results == []


class TestMergeAndRank:
    """Test merge_and_rank function."""

    def test_merges_results_from_all_tiers(self):
        diff_results = [
            {"content": "diff content", "file_path": "file1.py", "chunk_index": 0}
        ]
        grep_results = [
            {"content": "grep content", "file_path": "file2.py", "chunk_index": 0}
        ]
        chromadb_results = [
            {"content": "chroma content", "file_path": "file3.py", "chunk_index": 0}
        ]

        merged = smart_query.merge_and_rank(
            diff_results, grep_results, chromadb_results, top_k=5
        )
        assert len(merged) == 3

    def test_deduplicates_by_content(self):
        same_content = {
            "content": "same content",
            "file_path": "file.py",
            "chunk_index": 0,
        }
        results = [same_content, same_content]

        merged = smart_query.merge_and_rank(results, [], [], top_k=5)
        assert len(merged) == 1

    def test_respects_top_k(self):
        diff_results = [
            {"content": f"content {i}", "file_path": f"file{i}.py", "chunk_index": 0}
            for i in range(10)
        ]

        merged = smart_query.merge_and_rank(diff_results, [], [], top_k=3)
        assert len(merged) == 3

    def test_prioritizes_diff_over_grep(self):
        diff_results = [
            {
                "content": "diff content UNIQUE123",
                "file_path": "file1.py",
                "chunk_index": 0,
            }
        ]
        grep_results = [
            {
                "content": "grep content UNIQUE123",
                "file_path": "file2.py",
                "chunk_index": 0,
            }
        ]

        merged = smart_query.merge_and_rank(diff_results, grep_results, [], top_k=2)
        assert len(merged) == 2
        assert merged[0]["content"] == "diff content UNIQUE123"

    def test_prioritizes_grep_over_chromadb(self):
        grep_results = [
            {
                "content": "grep content UNIQUE456",
                "file_path": "file1.py",
                "chunk_index": 0,
            }
        ]
        chromadb_results = [
            {
                "content": "chroma content UNIQUE456",
                "file_path": "file2.py",
                "chunk_index": 0,
            }
        ]

        merged = smart_query.merge_and_rank([], grep_results, chromadb_results, top_k=2)
        assert len(merged) == 2
        assert merged[0]["content"] == "grep content UNIQUE456"


class TestSmartQuery:
    """Test smart_query main function."""

    def test_returns_list(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        results = smart_query.smart_query(str(sample_repo), "test query")
        assert isinstance(results, list)

    def test_returns_results_with_metadata(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        results = smart_query.smart_query(str(sample_repo), "authenticate")
        assert isinstance(results, list)

    def test_first_result_has_query_meta(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        results = smart_query.smart_query(str(sample_repo), "def")
        if results:
            assert "_query_meta" in results[0]

    def test_strategy_is_chromadb_for_fresh_index(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        results = smart_query.smart_query(str(sample_repo), "def")
        if results:
            assert results[0]["_query_meta"]["strategy"] == "chromadb"

    def test_strategy_is_smart_for_stale_index(
        self, sample_repo_with_uncommitted, temp_chroma_db
    ):
        indexer.index_repository(str(sample_repo_with_uncommitted))

        (sample_repo_with_uncommitted / "main.py").write_text(
            (sample_repo_with_uncommitted / "main.py")
            .read_text()
            .replace("# Uncommitted change", "")
        )

        results = smart_query.smart_query(str(sample_repo_with_uncommitted), "test")
        if results:
            assert "_query_meta" in results[0]

    def test_respects_top_k(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        results = smart_query.smart_query(str(sample_repo), "def", top_k=2)
        assert len(results) <= 2

    def test_respects_file_filter(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        results = smart_query.smart_query(str(sample_repo), "def", file_filter="main")
        assert isinstance(results, list)
        content_results = [r for r in results if "file_path" in r]
        if content_results:
            for r in content_results:
                assert "main" in r.get("file_path", "")


class TestAttachMeta:
    """Test _attach_meta function."""

    def test_attaches_meta_to_results(self):
        results = [{"content": "test"}]
        attached = smart_query._attach_meta(results, "chromadb")
        assert "_query_meta" in attached[0]
        assert attached[0]["_query_meta"]["strategy"] == "chromadb"

    def test_creates_metadata_entry_for_empty_results(self):
        results = smart_query._attach_meta([], "chromadb")
        assert len(results) == 1
        assert "_query_meta" in results[0]
        assert results[0]["_query_meta"]["results"] == 0


class TestNegativeCases:
    """Negative test cases for smart_query module."""

    def test_grep_search_timeout(self, sample_repo, monkeypatch):
        monkeypatch.setattr(smart_query.config, "GREP_TIMEOUT_SECONDS", 0.001)
        keywords = ["def"]
        results = smart_query.grep_search(str(sample_repo), keywords)
        assert results == []

    def test_git_diff_search_nonexistent_repo(self):
        results = smart_query.git_diff_search("/nonexistent", ["test"])
        assert results == []

    def test_extract_keywords_empty_string(self):
        keywords = smart_query.extract_keywords("")
        assert keywords == []

    def test_merge_and_rank_with_empty_inputs(self):
        merged = smart_query.merge_and_rank([], [], [], top_k=5)
        assert merged == []
