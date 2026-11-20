import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ollama_knowledge_graph as local
from llm_knowledge_graph import Edge, Node, PSYCHOLOGICAL_TACTICS, StrategyGraph, build_graph, load_reports, main, validate_file, validate_graph


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.report = {"source_row_id": "001", "description": "They asked me to buy gift cards."}
        self.graph = StrategyGraph(nodes=[
            Node(id="actor", type="Actor", label="Requester", status="reported", evidence="They"),
            Node(id="action", type="Action", label="Buy gift cards", status="requested", evidence="buy gift cards"),
        ], edges=[Edge(source="actor", target="action", relation="requests_action", polarity="affirmed", evidence=self.report["description"])])

    def test_valid_graph_and_requested_status(self):
        graph = build_graph(self.report, self.graph)
        self.assertEqual(graph.number_of_edges(), 1)
        self.assertEqual(graph.nodes["action"]["status"], "requested")

    def test_rejects_bad_evidence(self):
        self.graph.nodes[0].evidence = "invented company"
        self.assertTrue(validate_graph(self.report, self.graph))

    def test_rejects_missing_endpoint(self):
        self.graph.edges[0].target = "missing"
        with self.assertRaises(ValueError):
            build_graph(self.report, self.graph)

    def test_rejects_reversed_endpoint_types(self):
        self.graph.edges[0].source = "action"
        self.graph.edges[0].target = "actor"
        self.assertTrue(validate_graph(self.report, self.graph))

    def test_rejects_duplicate_ids(self):
        self.graph.nodes.append(self.graph.nodes[0])
        self.assertTrue(validate_graph(self.report, self.graph))

    def test_allows_empty_graph(self):
        self.assertEqual(validate_graph(self.report, StrategyGraph(nodes=[], edges=[])), [])

    def test_loader_preserves_text_and_identifiers(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "reports.csv"
            source.write_text('scam_id,description\n000,\n001,"  Exact wording.  "\n002,Other\n', encoding="utf-8")
            reports = load_reports(source, limit=1)
        self.assertEqual(reports[0]["source_row_id"], "001")
        self.assertEqual(reports[0]["description"], "  Exact wording.  ")

    def test_preview_does_not_call_api(self):
        with patch("llm_knowledge_graph.RUN_API", False), patch("llm_knowledge_graph.load_reports", return_value=[self.report]), patch("llm_knowledge_graph.extract_report") as extractor, patch("builtins.print") as output:
            main()
            extractor.assert_not_called()
            self.assertIn(self.report["description"], output.call_args_list[0].args[0])

    def test_validate_saved_graph_does_not_call_api(self):
        saved = {"model": "offline", "report": self.report, "graph": self.graph.model_dump()}
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "report_1.json"
            destination.write_text(json.dumps(saved), encoding="utf-8")
            with patch("llm_knowledge_graph.extract_report") as extractor:
                graph = validate_file(destination)
                self.assertEqual(graph.number_of_edges(), 1)
                extractor.assert_not_called()

    def test_extract_saves_readable_json_without_api_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.multiple("llm_knowledge_graph", RUN_API=True, OUTPUT=Path(directory)), patch("llm_knowledge_graph.load_reports", return_value=[self.report]), patch("llm_knowledge_graph.extract_report", return_value=self.graph):
                main()
            saved = json.loads((Path(directory) / "report_1.json").read_text())
            self.assertEqual(saved["report"], self.report)
            self.assertEqual(saved["graph"], self.graph.model_dump())

    def test_existing_output_stops_before_api_call(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "report_1.json"
            destination.write_text("existing result")
            with patch.multiple("llm_knowledge_graph", RUN_API=True, OUTPUT=Path(directory)), patch("llm_knowledge_graph.load_reports", return_value=[self.report]), patch("llm_knowledge_graph.extract_report") as extractor:
                with self.assertRaises(FileExistsError):
                    main()
                extractor.assert_not_called()
            self.assertEqual(destination.read_text(), "existing result")


class PsychologicalTacticTests(unittest.TestCase):
    def setUp(self):
        self.report = {"source_row_id": "tactic-example", "description": "They said my account would close today unless I sent payment."}
        self.graph = StrategyGraph(nodes=[
            Node(id="claim", type="Claim", label="Account closes today", status="reported", evidence="my account would close today"),
            Node(id="tactic", type="PsychologicalTactic", label="Urgency and Scarcity", status="reported", evidence="today"),
            Node(id="action", type="Action", label="Send payment", status="requested", evidence="sent payment"),
        ], edges=[
            Edge(source="claim", target="tactic", relation="expresses_tactic", polarity="affirmed", evidence=self.report["description"]),
            Edge(source="tactic", target="action", relation="motivates_action", polarity="affirmed", evidence=self.report["description"]),
        ])

    def test_builds_claim_tactic_action_graph(self):
        graph = build_graph(self.report, self.graph)
        self.assertEqual(graph.number_of_edges(), 2)
        self.assertEqual(graph.nodes["tactic"]["type"], "PsychologicalTactic")
        self.assertEqual(graph.nodes["action"]["status"], "requested")

    def test_accepts_all_nine_category_names(self):
        self.assertEqual(len(PSYCHOLOGICAL_TACTICS), 9)
        for category in PSYCHOLOGICAL_TACTICS:
            with self.subTest(category=category):
                self.graph.nodes[1].label = category
                self.assertEqual(validate_graph(self.report, self.graph), [])

    def test_rejects_noncanonical_tactic_label(self):
        self.graph.nodes[1].label = "Urgency"
        errors = validate_graph(self.report, self.graph)
        self.assertTrue(any("Unknown psychological tactic category" in error for error in errors))

    def test_rejects_reversed_tactic_links(self):
        for edge in self.graph.edges:
            edge.source, edge.target = edge.target, edge.source
        errors = validate_graph(self.report, self.graph)
        self.assertEqual(sum("Invalid endpoint types" in error for error in errors), 2)

    def test_rejects_unsupported_tactic_evidence(self):
        self.graph.nodes[1].evidence = "Only two gift cards left"
        self.assertTrue(validate_graph(self.report, self.graph))


class OllamaTests(unittest.TestCase):
    def test_invalid_graph_is_rejected_after_two_attempts(self):
        report = {"source_row_id": "001", "description": "No details."}
        invalid = {
            "nodes": [{"id": "actor", "type": "Actor", "label": "Caller", "status": "reported", "evidence": "invented quote"}],
            "edges": [],
        }
        response = json.dumps({"message": {"content": json.dumps(invalid)}}).encode()
        with patch.object(local, "urlopen") as connection:
            connection.return_value.__enter__.return_value.read.return_value = response
            with self.assertRaisesRegex(ValueError, "still invalid after one correction"):
                local.extract_report(report, "offline")
            self.assertEqual(connection.call_count, 2)

    def test_invalid_relation_is_sent_back_for_correction(self):
        report = {"source_row_id": "001", "description": "Respond now or coverage ends."}
        invalid = {
            "nodes": [
                {"id": "action", "type": "Action", "label": "Respond", "status": "requested", "evidence": "Respond now"},
                {"id": "claim", "type": "Claim", "label": "Coverage ends", "status": "reported", "evidence": "coverage ends"},
            ],
            "edges": [{"source": "action", "target": "claim", "relation": "promises_benefit", "polarity": "affirmed", "evidence": report["description"]}],
        }
        corrected = {"nodes": invalid["nodes"], "edges": []}
        responses = [json.dumps({"message": {"content": json.dumps(graph)}}).encode() for graph in [invalid, corrected]]
        with patch.object(local, "urlopen") as connection:
            connection.return_value.__enter__.return_value.read.side_effect = responses
            graph = local.extract_report(report, "offline")
        self.assertEqual(graph.edges, [])
        self.assertEqual(connection.call_count, 2)
        correction = json.loads(connection.call_args.args[0].data)["messages"][-1]["content"]
        self.assertIn("Invalid endpoint types", correction)
        self.assertIn("A threat is not a promised benefit", correction)
        schema = json.loads(connection.call_args.args[0].data)["format"]
        self.assertNotIn("const", schema["properties"]["nodes"])
        options = schema["properties"]["edges"]["items"]["anyOf"]
        promise = next(option for option in options if option["properties"]["relation"]["enum"] == ["promises_benefit"])
        self.assertEqual(promise["properties"]["source"]["enum"], ["claim"])
        self.assertEqual(promise["properties"]["target"]["enum"], ["claim"])

    def test_correction_schema_constrains_tactic_direction(self):
        graph = StrategyGraph(nodes=[
            Node(id="claim", type="Claim", label="Deadline", status="reported", evidence="today"),
            Node(id="tactic", type="PsychologicalTactic", label="Urgency and Scarcity", status="reported", evidence="today"),
        ], edges=[])
        schema = local.correction_schema(graph)
        options = schema["properties"]["edges"]["items"]["anyOf"]
        tactic = next(option for option in options if option["properties"]["relation"]["enum"] == ["expresses_tactic"])
        self.assertEqual(tactic["properties"]["source"]["enum"], ["claim"])
        self.assertEqual(tactic["properties"]["target"]["enum"], ["tactic"])

    def test_local_request_uses_shared_schema_and_only_description(self):
        report = {"source_row_id": "001", "description": "No details.", "PT_names": "Withheld reference"}
        response = {"message": {"content": '{"nodes": [], "edges": []}'}}
        with patch.object(local, "urlopen") as connection:
            connection.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            graph = local.extract_report(report, "qwen2.5:7b")
        request = connection.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "http://localhost:11434/api/chat")
        self.assertEqual(payload["format"], StrategyGraph.model_json_schema())
        self.assertEqual(payload["keep_alive"], "30m")
        self.assertEqual(payload["options"]["num_predict"], local.MAX_OUTPUT_TOKENS)
        self.assertEqual(connection.call_args.kwargs["timeout"], local.REQUEST_TIMEOUT)
        self.assertEqual(payload["messages"][1]["content"], report["description"])
        self.assertNotIn("Withheld reference", request.data.decode())
        self.assertEqual(graph.nodes, [])

    def test_preview_does_not_contact_ollama(self):
        report = {"source_row_id": "001", "description": "Local preview."}
        with patch.object(local, "RUN_LOCAL", False), patch.object(local, "load_sample", return_value=[report]), patch.object(local, "urlopen") as connection, patch("builtins.print"):
            local.main()
            connection.assert_not_called()

    def test_token_limited_output_is_not_accepted_or_retried(self):
        report = {"source_row_id": "001", "description": "No details."}
        response = {"done_reason": "length", "message": {"content": '{"nodes": [], "edges": []}'}}
        with patch.object(local, "urlopen") as connection:
            connection.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            with self.assertRaisesRegex(ValueError, "potentially incomplete"):
                local.extract_report(report, "offline")
            self.assertEqual(connection.call_count, 1)

    def test_local_output_works_with_shared_validator(self):
        report = {"source_row_id": "001", "description": "No details."}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(local, "RUN_LOCAL", True), patch.object(local, "OUTPUT", Path(directory)), patch.object(local, "load_sample", return_value=[report]), patch.object(local, "extract_report", return_value=StrategyGraph(nodes=[], edges=[])) as extractor:
                local.main()
                local.main()
                self.assertEqual(extractor.call_count, 1)
            graph = validate_file(Path(directory) / "report_1.json")
            self.assertEqual(graph.graph["source_row_id"], "001")

    def test_resume_rejects_different_model(self):
        report = {"source_row_id": "001", "description": "No details."}
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "report_1.json"
            destination.write_text(json.dumps({"backend": "ollama", "model": "different-model", "report": report}))
            with patch.object(local, "RUN_LOCAL", True), patch.object(local, "OUTPUT", Path(directory)), patch.object(local, "load_sample", return_value=[report]), patch.object(local, "extract_report") as extractor:
                with self.assertRaisesRegex(ValueError, "Saved report or model differs"):
                    local.main()
                extractor.assert_not_called()

    def test_request_failure_is_logged_and_next_report_runs(self):
        reports = [
            {"source_row_id": "001", "description": "First report."},
            {"source_row_id": "002", "description": "Second report."},
        ]
        for error in [TimeoutError("timed out"), local.URLError("connection refused"), local.HTTPException("connection closed")]:
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as directory:
                with patch.object(local, "RUN_LOCAL", True), patch.object(local, "OUTPUT", Path(directory)), patch.object(local, "load_sample", return_value=reports), patch.object(local, "extract_report", side_effect=[error, StrategyGraph(nodes=[], edges=[])]):
                    local.main()
                failure = json.loads((Path(directory) / "failures.jsonl").read_text())
                self.assertEqual(failure["report"], reports[0])
                self.assertEqual(failure["error_type"], type(error).__name__)
                self.assertFalse((Path(directory) / "report_1.json").exists())
                self.assertEqual(validate_file(Path(directory) / "report_2.json").graph["source_row_id"], "002")


if __name__ == "__main__":
    unittest.main()