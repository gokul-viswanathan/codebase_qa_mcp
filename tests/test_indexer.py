"""Tests for indexer module."""

import os
import re
import subprocess
from pathlib import Path

import pytest

from codebase_qa_mcp import indexer


class TestGetCollectionName:
    """Test _get_collection_name function."""

    def test_basic_repo_name(self):
        result = indexer._get_collection_name("/home/user/my-project")
        assert result == "my-project"

    def test_short_name_appended(self):
        result = indexer._get_collection_name("/ab")
        assert "repo" in result.lower()
        assert len(result) >= 3

    def test_special_characters_replaced(self):
        result = indexer._get_collection_name("/home/user/my.project!")
        assert all(c.isalnum() or c in "_-" for c in result)

    def test_max_length_63(self):
        long_path = "/home/" + "a" * 100
        result = indexer._get_collection_name(long_path)
        assert len(result) <= 63

    def test_hyphen_stripped(self):
        result = indexer._get_collection_name("/home/user/-project-")
        assert not result.startswith("-")
        assert not result.endswith("-")


class TestGetHeadSha:
    """Test _get_head_sha function."""

    def test_returns_sha_for_git_repo(self, sample_repo):
        sha = indexer._get_head_sha(str(sample_repo))
        assert sha is not None
        assert len(sha) == 40

    def test_returns_none_for_non_git_dir(self, non_git_dir):
        sha = indexer._get_head_sha(str(non_git_dir))
        assert sha is None

    def test_returns_none_for_nonexistent_path(self):
        sha = indexer._get_head_sha("/nonexistent/path")
        assert sha is None


class TestShouldSkipDir:
    """Test _should_skip_dir function."""

    def test_git_dir_skipped(self):
        assert indexer._should_skip_dir(".git") is True

    def test_node_modules_skipped(self):
        assert indexer._should_skip_dir("node_modules") is True

    def test_venv_skipped(self):
        assert indexer._should_skip_dir(".venv") is True
        assert indexer._should_skip_dir("venv") is True

    def test_pycache_skipped(self):
        assert indexer._should_skip_dir("__pycache__") is True

    def test_regular_dir_not_skipped(self):
        assert indexer._should_skip_dir("src") is False
        assert indexer._should_skip_dir("tests") is False

    def test_egg_info_skipped(self):
        assert indexer._should_skip_dir("mypackage.egg-info") is True


class TestLoadFiles:
    """Test load_files function."""

    def test_loads_python_files(self, sample_repo):
        files = indexer.load_files(str(sample_repo))
        paths = [f["path"] for f in files]
        assert any("main.py" in p for p in paths)

    def test_loads_javascript_files(self, sample_repo):
        files = indexer.load_files(str(sample_repo))
        paths = [f["path"] for f in files]
        assert any("app.js" in p for p in paths)

    def test_loads_yaml_files(self, sample_repo):
        files = indexer.load_files(str(sample_repo))
        paths = [f["path"] for f in files]
        assert any("config.yaml" in p for p in paths)

    def test_loads_markdown_files(self, sample_repo):
        files = indexer.load_files(str(sample_repo))
        paths = [f["path"] for f in files]
        assert any("README.md" in p for p in paths)

    def test_skips_git_directory(self, sample_repo):
        files = indexer.load_files(str(sample_repo))
        paths = [f["path"] for f in files]
        assert not any(".git" in p for p in paths)

    def test_returns_language_for_each_file(self, sample_repo):
        files = indexer.load_files(str(sample_repo))
        for f in files:
            assert "language" in f
            assert "path" in f
            assert "content" in f

    def test_empty_repo_returns_empty_list(self, empty_repo):
        files = indexer.load_files(str(empty_repo))
        assert files == []

    def test_respects_supported_extensions(self, sample_repo):
        (sample_repo / "test.xyz").write_text("unknown extension")
        files = indexer.load_files(str(sample_repo))
        paths = [f["path"] for f in files]
        assert not any("test.xyz" in p for p in paths)


class TestChunkFile:
    """Test chunk_file function."""

    def test_chunks_python_file(self, mock_file_dict):
        chunks = indexer.chunk_file(mock_file_dict)
        assert len(chunks) > 0
        assert all("text" in c for c in chunks)
        assert all("metadata" in c for c in chunks)

    def test_chunk_metadata_contains_file_path(self, mock_file_dict):
        chunks = indexer.chunk_file(mock_file_dict)
        for c in chunks:
            assert c["metadata"]["file_path"] == "test.py"

    def test_chunk_metadata_contains_language(self, mock_file_dict):
        chunks = indexer.chunk_file(mock_file_dict)
        for c in chunks:
            assert c["metadata"]["language"] == "python"

    def test_chunk_metadata_contains_index(self, mock_file_dict):
        chunks = indexer.chunk_file(mock_file_dict)
        indices = [c["metadata"]["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_empty_file_returns_empty_list(self):
        file_dict = {"path": "empty.py", "content": "", "language": "python"}
        chunks = indexer.chunk_file(file_dict)
        assert chunks == []


class TestIndexRepository:
    """Test index_repository function."""

    def test_full_index_returns_stats(self, sample_repo, temp_chroma_db):
        result = indexer.index_repository(str(sample_repo))

        assert "collection" in result
        assert "repo_path" in result
        assert "files_indexed" in result
        assert "chunks_created" in result
        assert "commit_sha" in result

    def test_indexes_files(self, sample_repo, temp_chroma_db):
        result = indexer.index_repository(str(sample_repo))
        assert result["files_indexed"] > 0

    def test_creates_chunks(self, sample_repo, temp_chroma_db):
        result = indexer.index_repository(str(sample_repo))
        assert result["chunks_created"] > 0

    def test_empty_repo_returns_zero_files(self, empty_repo, temp_chroma_db):
        result = indexer.index_repository(str(empty_repo))
        assert result["files_indexed"] == 0
        assert result["chunks_created"] == 0


class TestGetChangedFiles:
    """Test get_changed_files function."""

    def test_detects_added_files(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        first_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=sample_repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        (sample_repo / "new_feature.py").write_text('"""New feature."""')
        subprocess.run(["git", "add", "new_feature.py"], cwd=sample_repo, check=True)
        subprocess.run(
            ["git", "commit", "-m", "Add new feature"], cwd=sample_repo, check=True
        )

        changes = indexer.get_changed_files(str(sample_repo), first_sha)
        assert "new_feature.py" in changes["added"]

    def test_detects_modified_files(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))

        first_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=sample_repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        (sample_repo / "main.py").write_text(
            (sample_repo / "main.py").read_text() + "\n# Modified\n"
        )
        subprocess.run(["git", "add", "main.py"], cwd=sample_repo, check=True)
        subprocess.run(
            ["git", "commit", "-m", "Modify main.py"], cwd=sample_repo, check=True
        )

        changes = indexer.get_changed_files(str(sample_repo), first_sha)
        assert "main.py" in changes["modified"]

    def test_handles_no_changes(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        head_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=sample_repo,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        changes = indexer.get_changed_files(str(sample_repo), head_sha)
        assert changes["added"] == []
        assert changes["modified"] == []
        assert changes["deleted"] == []

    def test_handles_nonexistent_repo(self):
        changes = indexer.get_changed_files("/nonexistent/repo", "abc123")
        assert changes == {"added": [], "modified": [], "deleted": []}


class TestUpdateIndex:
    """Test update_index function."""

    def test_update_index_full_index_when_no_state(self, temp_dir, temp_chroma_db):
        import tempfile
        import shutil

        repo_path = Path(tempfile.mkdtemp())
        (repo_path / "test.py").write_text('"""Test."""\ndef foo(): pass')
        subprocess.run(["git", "init"], cwd=repo_path, check=True)
        subprocess.run(
            ["git", "config", "user.email", "t@t.com"], cwd=repo_path, check=True
        )
        subprocess.run(["git", "config", "user.name", "T"], cwd=repo_path, check=True)
        subprocess.run(["git", "add", "."], cwd=repo_path, check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=repo_path, check=True)

        result = indexer.update_index(str(repo_path))
        assert (
            "files_indexed" in result
            or "chunks_created" in result
            or "files_added" in result
        )

        shutil.rmtree(repo_path, ignore_errors=True)

    def test_update_index_already_up_to_date(self, sample_repo, temp_chroma_db):
        indexer.index_repository(str(sample_repo))
        result = indexer.update_index(str(sample_repo))
        assert result.get("status") == "already_up_to_date"


class TestStatePersistence:
    """Test state file read/write functions."""

    def test_write_and_read_state(self, temp_chroma_db, monkeypatch):
        monkeypatch.setenv("CODEBASE_QA_CHROMA_PATH", str(temp_chroma_db))

        collection_name = "test-collection"
        state = {
            "repo_path": "/test/repo",
            "last_commit_sha": "abc123",
            "collection_name": collection_name,
        }

        indexer._write_state(collection_name, state)
        read_state = indexer._read_state(collection_name)

        assert read_state == state

    def test_read_nonexistent_state(self, temp_chroma_db, monkeypatch):
        monkeypatch.setenv("CODEBASE_QA_CHROMA_PATH", str(temp_chroma_db))

        state = indexer._read_state("nonexistent-collection")
        assert state == {}


class TestNegativeCases:
    """Negative test cases for indexer module."""

    def test_nonexistent_repo_path(self, temp_chroma_db):
        result = indexer.load_files("/nonexistent/path")
        assert result == []

    def test_file_with_unsupported_extension(self, temp_dir):
        test_file = temp_dir / "test.xyz"
        test_file.write_text("content")

        files = indexer.load_files(str(temp_dir))
        paths = [f["path"] for f in files]
        assert "test.xyz" not in paths

    def test_binary_file_skipped(self, temp_dir):
        binary_file = temp_dir / "binary.bin"
        binary_file.write_bytes(b"\x00\x01\x02\x03 Binary content \xff\xfe")

        files = indexer.load_files(str(temp_dir))
        paths = [f["path"] for f in files]
        assert "binary.bin" not in paths

    def test_empty_file_skipped(self, temp_dir):
        empty_file = temp_dir / "empty.py"
        empty_file.write_text("")

        files = indexer.load_files(str(temp_dir))
        paths = [f["path"] for f in files]
        assert "empty.py" not in paths
