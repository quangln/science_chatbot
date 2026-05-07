import io
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import main


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------

def make_author(name: str) -> SimpleNamespace:
    """Return a minimal author object with a .name attribute."""
    return SimpleNamespace(name=name)


def make_arxiv_result(
    title="Test Paper",
    authors=("Alice Smith",),
    year=2022,
    summary="An abstract.",
    entry_id="http://arxiv.org/abs/2201.00001v1",
) -> MagicMock:
    """Build a fake arxiv.Result with the fields our code actually reads."""
    r = MagicMock()
    r.title = title
    r.authors = [make_author(a) for a in authors]
    r.published = datetime(year, 6, 1)
    r.summary = summary
    r.entry_id = entry_id
    return r


def make_stream(texts: list) -> MagicMock:
    """Return a mock that behaves like the context manager returned by client.messages.stream.

    text_stream is set to *texts* so that iterating over it yields the
    provided strings in order, simulating streamed Claude output.
    """
    s = MagicMock()
    # __enter__ must return the stream object itself so the `with ... as stream`
    # pattern works; __exit__ returning False lets exceptions propagate normally.
    s.__enter__ = MagicMock(return_value=s)
    s.__exit__ = MagicMock(return_value=False)
    s.text_stream = texts
    return s


def make_ss_response(papers: list) -> MagicMock:
    """Return a mock httpx response whose .json() yields a Semantic Scholar data list."""
    resp = MagicMock()
    resp.json.return_value = {"data": papers}
    resp.raise_for_status = MagicMock()
    return resp


def make_ss_paper(title, author="Bob Jones", year=2021, abstract="Abstract.", tldr=None):
    """Build a minimal Semantic Scholar paper dict matching the API response shape."""
    return {
        "title": title,
        "authors": [{"name": author}],
        "year": year,
        "abstract": abstract,
        "tldr": tldr,
    }


# ---------------------------------------------------------------------------
# search_papers
# ---------------------------------------------------------------------------

class TestSearchPapers(unittest.TestCase):
    """Tests for the arXiv search subcommand."""

    @patch("main.arxiv_client")
    def test_returns_matching_results(self, mock_client):
        paper = make_arxiv_result(title="Attention is All You Need")
        mock_client.results.return_value = [paper]
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            result = main.search_papers("transformers")
        self.assertEqual(result, [paper])
        self.assertIn("Attention is All You Need", out.getvalue())

    @patch("main.arxiv_client")
    def test_empty_results(self, mock_client):
        mock_client.results.return_value = []
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            result = main.search_papers("unknown topic xyz")
        self.assertEqual(result, [])
        self.assertIn("No papers found", out.getvalue())

    @patch("main.arxiv_client")
    def test_more_than_three_authors_shows_et_al(self, mock_client):
        paper = make_arxiv_result(authors=("A One", "B Two", "C Three", "D Four"))
        mock_client.results.return_value = [paper]
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            main.search_papers("topic")
        self.assertIn("et al.", out.getvalue())

    @patch("main.arxiv_client")
    def test_three_authors_no_et_al(self, mock_client):
        # Exactly three authors is still within the display limit — no truncation
        paper = make_arxiv_result(authors=("A One", "B Two", "C Three"))
        mock_client.results.return_value = [paper]
        with patch("sys.stdout", new_callable=io.StringIO) as out:
            main.search_papers("topic")
        self.assertNotIn("et al.", out.getvalue())

    @patch("main.arxiv_client")
    def test_passes_max_results_to_search(self, mock_client):
        mock_client.results.return_value = []
        with patch("sys.stdout", new_callable=io.StringIO):
            main.search_papers("topic", max_results=3)
        # Inspect the arxiv.Search object that was passed to client.results
        search_obj = mock_client.results.call_args[0][0]
        self.assertEqual(search_obj.max_results, 3)


# ---------------------------------------------------------------------------
# summarize_paper
# ---------------------------------------------------------------------------

class TestSummarizePaper(unittest.TestCase):
    """Tests for the arXiv paper summarisation subcommand."""

    def _mock_paper(self):
        return make_arxiv_result(title="BERT", authors=("Jacob Devlin",), summary="We present BERT.")

    @patch("main.arxiv_client")
    def test_strips_arxiv_prefix(self, mock_client):
        mock_client.results.return_value = [self._mock_paper()]
        with patch.object(main.client.messages, "stream", return_value=make_stream([])):
            with patch("sys.stdout", new_callable=io.StringIO):
                main.summarize_paper("arxiv:2301.07041")
        search_obj = mock_client.results.call_args[0][0]
        self.assertEqual(search_obj.id_list, ["2301.07041"])

    @patch("main.arxiv_client")
    def test_strips_url_prefix(self, mock_client):
        mock_client.results.return_value = [self._mock_paper()]
        with patch.object(main.client.messages, "stream", return_value=make_stream([])):
            with patch("sys.stdout", new_callable=io.StringIO):
                main.summarize_paper("https://arxiv.org/abs/2301.07041")
        search_obj = mock_client.results.call_args[0][0]
        self.assertEqual(search_obj.id_list, ["2301.07041"])

    @patch("main.arxiv_client")
    def test_exits_with_1_when_not_found(self, mock_client):
        mock_client.results.return_value = []
        with patch("sys.stdout", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as cm:
                main.summarize_paper("9999.99999")
        self.assertEqual(cm.exception.code, 1)

    @patch("main.arxiv_client")
    def test_streams_claude_response(self, mock_client):
        mock_client.results.return_value = [self._mock_paper()]
        stream = make_stream(["Summary ", "text."])
        with patch.object(main.client.messages, "stream", return_value=stream) as mock_stream:
            with patch("sys.stdout", new_callable=io.StringIO) as out:
                main.summarize_paper("2301.07041")
        mock_stream.assert_called_once()
        self.assertIn("Summary text.", out.getvalue())

    @patch("main.arxiv_client")
    def test_includes_paper_metadata_in_claude_prompt(self, mock_client):
        mock_client.results.return_value = [self._mock_paper()]
        stream = make_stream([])
        with patch.object(main.client.messages, "stream", return_value=stream) as mock_stream:
            with patch("sys.stdout", new_callable=io.StringIO):
                main.summarize_paper("2301.07041")
        content = mock_stream.call_args[1]["messages"][0]["content"]
        self.assertIn("BERT", content)
        self.assertIn("Jacob Devlin", content)


# ---------------------------------------------------------------------------
# generate_composition
# ---------------------------------------------------------------------------

class TestGenerateComposition(unittest.TestCase):
    """Tests for the Claude composition subcommand."""

    def test_calls_claude_with_correct_model(self):
        stream = make_stream(["Science text."])
        with patch.object(main.client.messages, "stream", return_value=stream) as mock_stream:
            with patch("sys.stdout", new_callable=io.StringIO):
                main.generate_composition("quantum entanglement")
        self.assertEqual(mock_stream.call_args[1]["model"], main.MODEL)

    def test_includes_topic_in_prompt(self):
        stream = make_stream([])
        with patch.object(main.client.messages, "stream", return_value=stream) as mock_stream:
            with patch("sys.stdout", new_callable=io.StringIO):
                main.generate_composition("quantum entanglement")
        content = mock_stream.call_args[1]["messages"][0]["content"]
        self.assertIn("quantum entanglement", content)

    def test_streams_output(self):
        stream = make_stream(["Hello ", "world."])
        with patch.object(main.client.messages, "stream", return_value=stream):
            with patch("sys.stdout", new_callable=io.StringIO) as out:
                main.generate_composition("topic")
        self.assertIn("Hello world.", out.getvalue())

    def test_uses_ephemeral_cache_on_system_prompt(self):
        # Verify the ephemeral cache_control is attached to the system prompt
        # block so the SDK can cache it across repeated calls.
        stream = make_stream([])
        with patch.object(main.client.messages, "stream", return_value=stream) as mock_stream:
            with patch("sys.stdout", new_callable=io.StringIO):
                main.generate_composition("topic")
        system = mock_stream.call_args[1]["system"]
        self.assertEqual(system[0]["cache_control"], {"type": "ephemeral"})


# ---------------------------------------------------------------------------
# generate_literature_review
# ---------------------------------------------------------------------------

class TestGenerateLiteratureReview(unittest.TestCase):
    """Tests for the multi-source literature review subcommand."""

    def _run(self, arxiv_papers, ss_data, stream_texts=None, max_papers=5):
        """Run generate_literature_review with mocked arXiv and Semantic Scholar.

        Returns (mock_stream_call, stdout_string) so callers can assert on both
        what was sent to Claude and what was printed to the user.
        """
        mock_local = MagicMock()
        mock_local.results.return_value = arxiv_papers
        stream = make_stream(stream_texts or ["Review text."])

        with patch("arxiv.Client", return_value=mock_local), \
             patch("main.httpx.get", return_value=make_ss_response(ss_data)), \
             patch.object(main.client.messages, "stream", return_value=stream) as mock_stream, \
             patch("sys.stdout", new_callable=io.StringIO) as out:
            main.generate_literature_review("transformers", max_papers=max_papers)

        return mock_stream, out.getvalue()

    def test_collects_papers_from_both_sources(self):
        arxiv_papers = [make_arxiv_result(title="ArXiv Paper", year=2020)]
        ss_data = [make_ss_paper("SS Paper")]
        mock_stream, _ = self._run(arxiv_papers, ss_data)
        prompt = mock_stream.call_args[1]["messages"][0]["content"]
        self.assertIn("ArXiv Paper", prompt)
        self.assertIn("SS Paper", prompt)

    def test_filters_papers_before_2011(self):
        papers = [
            make_arxiv_result(title="Old Paper", year=2005),
            make_arxiv_result(title="New Paper", year=2020),
        ]
        mock_stream, _ = self._run(papers, [])
        prompt = mock_stream.call_args[1]["messages"][0]["content"]
        self.assertNotIn("Old Paper", prompt)
        self.assertIn("New Paper", prompt)

    def test_deduplicates_same_title_across_sources(self):
        # The same paper title from arXiv and Semantic Scholar should appear
        # only once in the prompt sent to Claude.
        arxiv_papers = [make_arxiv_result(title="Attention Is All You Need", year=2017)]
        ss_data = [make_ss_paper("Attention Is All You Need", year=2017)]
        mock_stream, _ = self._run(arxiv_papers, ss_data)
        prompt = mock_stream.call_args[1]["messages"][0]["content"]
        self.assertEqual(prompt.count("Attention Is All You Need"), 1)

    def test_gracefully_handles_arxiv_failure(self):
        mock_local = MagicMock()
        mock_local.results.side_effect = Exception("arXiv down")
        ss_data = [make_ss_paper("SS Only Paper")]
        stream = make_stream(["Review."])

        with patch("arxiv.Client", return_value=mock_local), \
             patch("main.httpx.get", return_value=make_ss_response(ss_data)), \
             patch.object(main.client.messages, "stream", return_value=stream) as mock_stream, \
             patch("sys.stdout", new_callable=io.StringIO) as out:
            main.generate_literature_review("topic")

        # Claude should still be called using the Semantic Scholar papers alone
        mock_stream.assert_called_once()
        self.assertIn("arXiv unavailable", out.getvalue())

    def test_gracefully_handles_ss_failure(self):
        arxiv_papers = [make_arxiv_result(title="ArXiv Only", year=2020)]
        mock_local = MagicMock()
        mock_local.results.return_value = arxiv_papers
        stream = make_stream(["Review."])

        with patch("arxiv.Client", return_value=mock_local), \
             patch("main.httpx.get", side_effect=Exception("SS down")), \
             patch.object(main.client.messages, "stream", return_value=stream) as mock_stream, \
             patch("sys.stdout", new_callable=io.StringIO) as out:
            main.generate_literature_review("topic")

        mock_stream.assert_called_once()
        self.assertIn("Semantic Scholar unavailable", out.getvalue())

    def test_skips_claude_when_no_papers_found(self):
        mock_local = MagicMock()
        mock_local.results.return_value = []

        with patch("arxiv.Client", return_value=mock_local), \
             patch("main.httpx.get", side_effect=Exception("SS down")), \
             patch.object(main.client.messages, "stream", return_value=make_stream([])) as mock_stream, \
             patch("sys.stdout", new_callable=io.StringIO) as out:
            main.generate_literature_review("topic")

        mock_stream.assert_not_called()
        self.assertIn("No papers found", out.getvalue())

    def test_uses_tldr_when_abstract_is_missing(self):
        # Semantic Scholar papers without a full abstract carry a TL;DR field;
        # the code should fall back to that so the reference block isn't empty.
        ss_data = [make_ss_paper("TLDR Paper", abstract=None, tldr={"text": "TLDR summary here"})]
        mock_stream, _ = self._run([], ss_data)
        prompt = mock_stream.call_args[1]["messages"][0]["content"]
        self.assertIn("TLDR summary here", prompt)

    def test_respects_max_papers_limit_from_arxiv(self):
        papers = [make_arxiv_result(title=f"Paper {i}", year=2020) for i in range(10)]
        mock_stream, _ = self._run(papers, [], max_papers=3)
        prompt = mock_stream.call_args[1]["messages"][0]["content"]
        # Only 3 papers should appear (numbered [1], [2], [3])
        self.assertIn("[3]", prompt)
        self.assertNotIn("[4]", prompt)

    def test_includes_author_and_year_in_reference_block(self):
        arxiv_papers = [make_arxiv_result(title="My Paper", authors=("Jane Doe",), year=2023)]
        mock_stream, _ = self._run(arxiv_papers, [])
        prompt = mock_stream.call_args[1]["messages"][0]["content"]
        self.assertIn("Doe", prompt)
        self.assertIn("2023", prompt)


if __name__ == "__main__":
    unittest.main()
