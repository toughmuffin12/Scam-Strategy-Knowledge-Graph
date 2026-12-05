from __future__ import annotations
import hashlib, json, pathlib, tempfile, unittest
from sskg_construction.canonicalize import apply_mappings, retrieve_candidates
from sskg_construction.pipeline import run_stage1
from sskg_construction.refine import apply_refinement
from test_assembly import fixture, TEXT, DIGEST

ROOT = pathlib.Path(__file__).resolve().parents[1]


class FakeClient:
    def __init__(self): self.calls = [];self.users=[]
    def complete_json(self, *, system, user, schema_dir, schema_file, schema_name, output_dir):
        self.calls.append(schema_file);self.users.append(user)
        p1, p2 = fixture()
        if schema_file == "joint_output.schema.json":
            payload = {**p1, **p2}
        elif schema_file == "pass1_output.schema.json": payload = p1
        elif schema_file == "pass2_output.schema.json": payload = p2
        else: raise AssertionError(schema_file)
        output_dir.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({"choices": [{"message": {"content": json.dumps(payload)}, "finish_reason": "stop"}]}).encode()
        (output_dir / "attempt_01_response.bin").write_bytes(raw)
        (output_dir / "raw_model_response.txt").write_text(json.dumps(payload), encoding="utf-8")
        (output_dir / "request.json").write_text(json.dumps({"schema": schema_file}), encoding="utf-8")
        return {"payload": payload, "envelope": {"model": "mock-model"}, "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "request": {},"response_sha256":"a"*64,"attempt":2}


class PipelineIntegrationTests(unittest.TestCase):
    def test_real_stage_runner_with_mocked_model_joint_and_two_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            client = FakeClient(); root = pathlib.Path(temp)
            joint = run_stage1("r1", TEXT, client, ROOT, root, arm="joint")
            two = run_stage1("r1", TEXT, client, ROOT, root, arm="two_pass")
            self.assertEqual(len(client.calls), 3)
            self.assertEqual(joint["status"], "complete")
            self.assertEqual(two["status"], "complete")
            self.assertEqual(joint["narrative_sha256"], DIGEST)
            self.assertTrue((root / "joint/r1/stage1_joint/request.json").exists())
            self.assertTrue((root / "two_pass/r1/stage1_pass1/raw_model_response.txt").exists())
            self.assertTrue((root / "two_pass/r1/raw_graph.json").exists())
            self.assertTrue(all("ref_item_id" not in user and "researcher-accepted" not in user for user in client.users))
            self.assertTrue(all(n['provenance']['response_sha256']=='a'*64 and n['provenance']['response_attempt']==2 for n in two['nodes']))

    def test_canonical_mapping_keeps_original_predicate_and_instances(self):
        p1,p2=fixture()
        from sskg_construction.assemble import assemble_report
        graph=assemble_report("r1",TEXT,p1,p2,ROOT/"schemas")
        event_ids=[n["node_id"] for n in graph["nodes"] if n["node_class"]=="Event" and n["label"]=="request"]
        mapped=apply_mappings(graph,[{"semantic_class":"relation_predicate","raw_label":"PRECEDES","context_key":"relation_predicate::PRECEDES::Event>Event","decision":"seed","canonical_id":"canon:precedes"}],TEXT)
        edge=next(e for e in mapped["edges"] if e["predicate_raw"]=="PRECEDES")
        self.assertEqual(edge["canonical_predicate_id"],"canon:precedes")
        self.assertEqual(edge["predicate_raw"],"PRECEDES")
        self.assertEqual(len(event_ids),2)

    def test_candidate_retrieval_is_not_equivalence(self):
        c=[{"canonical_id":"c1","raw_label":"asks for payment","definition":"a speaker requests money"}]
        result=retrieve_candidates("requests cash from the consumer",c)
        self.assertEqual(result[0]["candidate"]["canonical_id"],"c1")
        self.assertIn("retrieval_method",result[0])
        # Retrieval merely proposes the candidate; it does not mutate the graph or decide equivalence.

    def test_refinement_addition_uses_exact_evidence_and_logs_operation(self):
        p1,p2=fixture()
        from sskg_construction.assemble import assemble_report
        graph=assemble_report("r1",TEXT,p1,p2,ROOT/"schemas")
        response={"operations":[{"operation":"NO_OP","target_id":graph["nodes"][0]["node_id"],"record":None,"reason":"Supported by current graph","evidence":[]},{"operation":"ADD","target_id":None,"record":{"node_id":"__PROGRAM_ASSIGNED__","node_class":"Entity","local_id":"new","label":"$50","description":"Requested amount","entity_type_raw":"amount","canonical_type_id":None,"claimed_identity":None,"evidence":[{"quote":"$50"}],"provenance":{"stage":"__PROGRAM_ASSIGNED__","source_local_id":"__PROGRAM_ASSIGNED__","response_sha256":"__PROGRAM_ASSIGNED__"}},"reason":"The amount is explicitly stated","evidence":[{"quote":"$50"}]}],"unresolved":[]}
        refined,log=apply_refinement(graph,response,TEXT,ROOT/"schemas")
        self.assertEqual(len(refined["nodes"]),len(graph["nodes"])+1)
        self.assertEqual(refined["status"],"partial")
        self.assertNotEqual(refined["nodes"][-1]["node_id"],"model:will-be-replaced")
        self.assertIsNone(refined["nodes"][-1]["canonical_type_id"])
        self.assertTrue(any(x['reason']=='canonicalization_pending_for_refined_records' for x in refined['unresolved']))
        self.assertEqual(log[-1]["application"],"applied")
        self.assertEqual(refined["nodes"][-1]["evidence"][0]["quote"],"$50")


if __name__ == "__main__": unittest.main()
