#!/usr/bin/env python3
"""Testy jednostkowe i regresyjne systemu klienta oraz nowego modułu czatu JYN_OS v3.0."""

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

current_dir = Path(__file__).resolve().parent
parent_dir = current_dir.parent
if str(parent_dir) not in sys.path:
    sys.path.insert(0, str(parent_dir))

from JYN_OS.chat_engine import (
    JynChatEngine,
    build_polish_chat_messages,
    clean_polish_response,
    compute_turn_options,
)
from JYN_OS.config import (
    CANONICAL_MODELS_PRIORITY,
    DEFAULT_SYSTEM_PROMPT_PL,
    SHIP_MODELS_CATALOG,
    JynOSConfig,
    resolve_auth_token,
    select_canonical_base_for_host,
)
from JYN_OS.mcp_client import SvlMcpClient
from JYN_OS.ollama_client import SvlOllamaClient
from JYN_OS.shell import JynOSShell
from JYN_OS.ssh_client import Svl364SshClient
from JYN_OS.svl364_standalone_ollama import _merged_ship_models, _select_execution_candidates


class TestJynOSCanonicalModelsSuite(unittest.TestCase):
    def setUp(self):
        self.cfg = JynOSConfig.load_from_env()

    def test_catalog_has_exact_13_canonical_ship_models_and_no_qwen_1_5b(self):
        self.assertEqual(len(SHIP_MODELS_CATALOG), 13)
        names = [m["name"] for m in SHIP_MODELS_CATALOG]
        self.assertIn("svl364-apex-uncensored:latest", names)
        self.assertIn("dolphin-mixtral:8x22b", names)
        self.assertIn("dolphin-llama3:70b", names)
        self.assertIn("wizard-vicuna-uncensored:30b", names)
        self.assertIn("dolphin-mixtral:8x7b", names)
        self.assertIn("dolphin-llama3:8b-v2.9-q2_K", names)
        self.assertIn("llama3.2-vision:90b", names)
        self.assertIn("llama3.2-vision:11b", names)
        self.assertIn("deepseek-r1:7b", names)
        self.assertIn("qwen2.5:7b", names)
        self.assertIn("qwen2.5-coder:7b", names)
        self.assertIn("llama3:8b", names)
        self.assertIn("mistral:7b", names)
        self.assertNotIn("qwen2.5:1.5b", names)
        self.assertNotIn("qwen2.5:1.5b", CANONICAL_MODELS_PRIORITY)
        self.assertEqual(self.cfg.vision_model, "llama3.2-vision:11b")

    def test_hardware_base_selection_uses_only_canonical_models(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SVL_APEX_BASE_MODEL", None)
            self.assertEqual(select_canonical_base_for_host(8.0), "qwen2.5:7b")
            self.assertEqual(select_canonical_base_for_host(16.0), "llama3.2-vision:11b")
            self.assertEqual(select_canonical_base_for_host(28.0), "wizard-vicuna-uncensored:30b")
            self.assertEqual(select_canonical_base_for_host(36.0), "dolphin-mixtral:8x7b")
            self.assertEqual(select_canonical_base_for_host(64.0), "dolphin-llama3:70b")

    def test_auth_token_resolver_finds_token(self):
        with patch.dict(os.environ, {"SVL_OPERATOR_TOKEN": "test-token"}):
            self.assertEqual(resolve_auth_token("http://127.0.0.1:3000/api/mcp/svl364"), "test-token")

    def test_ssh_client_detects_ship_key_and_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = Path(tmp) / "test_key"
            key.touch()
            ssh = Svl364SshClient(JynOSConfig(ssh_key_path=key, ssh_profile="Ship"))
            self.assertTrue(ssh.get_key_status()["private_key_exists"])
            self.assertEqual(ssh.config.ssh_profile, "Ship")

    def test_mcp_client_endpoints_defined(self):
        mcp = SvlMcpClient(self.cfg)
        endpoints = mcp.federated_endpoints
        self.assertIn("Universal MCP Hub (Ship 3334)", endpoints)
        self.assertIn("System MCP Gateway (3000/mcp/svl)", endpoints)
        self.assertIn("Ship MCP Gateway (3000/api/mcp/svl364)", endpoints)
        self.assertIn("Backend Python MCP (8085/mcp)", endpoints)

    def test_ollama_endpoints_and_target_switching(self):
        ollama = SvlOllamaClient(self.cfg)
        self.assertIn("11435", ollama.config.ship_ollama_url)
        self.assertIn("11434", ollama.config.local_ollama_url)
        self.assertFalse(ollama.config.chat_stream_enabled)
        self.assertEqual(ollama.config.get_active_model(), "svl364-apex-uncensored:latest")

        ollama.config.set_active_target("ship")
        self.assertEqual(ollama.config.active_ollama_target, "ship")
        self.assertEqual(ollama.config.get_active_ollama_url(), ollama.config.ship_ollama_url)


class TestRebuiltNonStreamingPolishChatModule(unittest.TestCase):
    def test_nonstreaming_request_without_default_system_prompt(self):
        cfg = JynOSConfig(local_model="svl364-apex-uncensored:latest", active_ollama_target="local", system_prompt="")
        client = SvlOllamaClient(cfg)
        reply = {
            "message": {"content": "Melduję pełną gotowość systemów pokładowych, Mateuszu."},
            "done": True,
            "model": "svl364-apex-uncensored:latest",
            "eval_count": 14,
            "eval_duration": 700_000_000,
        }
        with patch(
            "JYN_OS.ollama_client.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(reply, ensure_ascii=False).encode("utf-8")),
        ) as mock:
            result = client.chat("Zamelduj status")

        self.assertTrue(result["success"])
        self.assertEqual(mock.call_count, 1)
        payload = json.loads(mock.call_args.args[0].data.decode("utf-8"))
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["model"], "svl364-apex-uncensored:latest")
        self.assertEqual(payload["keep_alive"], -1)
        self.assertEqual(payload["messages"], [{"role": "user", "content": "Zamelduj status"}])

    def test_adaptive_fast_turn_options(self):
        cfg = JynOSConfig(chat_num_ctx=2048, chat_num_predict=384)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SVL_CHAT_NUM_PREDICT", None)
            short_opts = compute_turn_options("Cześć Jyn!", cfg)
            self.assertLessEqual(short_opts["num_predict"], 192)
            self.assertEqual(short_opts["num_ctx"], 2048)
            self.assertEqual(compute_turn_options("Wyjaśnij jak działa Linux", cfg)["num_predict"], 384)

            detailed_opts = compute_turn_options("Napisz skrypt w Pythonie i podaj szczegółowy raport architektury", cfg)
            self.assertGreaterEqual(detailed_opts["num_predict"], 768)
            self.assertEqual(detailed_opts["num_ctx"], 2048)

    def test_clean_polish_response_preserves_dialogue_content(self):
        raw = "<think>Analyzing in English...</think>\n[Jyn Mitek]: Sprawdziłam telemetrię statku, Mateuszu.\nUser: kolejne pytanie"
        self.assertEqual(clean_polish_response(raw), "Sprawdziłam telemetrię statku, Mateuszu.\nUser: kolejne pytanie")

    def test_chat_engine_slash_commands_and_session_memory(self):
        cfg = JynOSConfig()
        client = SvlOllamaClient(cfg)
        engine = JynChatEngine(config=cfg, ollama=client)

        cat_res = engine.send("/modele")
        self.assertTrue(cat_res.ok)
        self.assertTrue(cat_res.local_command)
        self.assertIn("dolphin-mixtral:8x22b", cat_res.reply)
        self.assertIn("qwen2.5:7b", cat_res.reply)

        reply = {
            "message": {"content": "Wszystkie 13 modeli pokładowych jest aktywnych, Mateuszu."},
            "done": True,
            "model": cfg.get_active_model(),
            "eval_count": 12,
            "eval_duration": 500_000_000,
        }
        with patch(
            "JYN_OS.ollama_client.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(reply, ensure_ascii=False).encode("utf-8")),
        ):
            turn = engine.send("Jakie modele działają?")
        self.assertTrue(turn.ok)
        self.assertEqual(len(engine.history), 2)

        clr = engine.send("/wyczysc")
        self.assertTrue(clr.ok)
        self.assertEqual(engine.history, [])

    def test_svl364_ship_catalog_never_substitutes_requested_model(self):
        with patch(
            "JYN_OS.svl364_standalone_ollama._fetch_upstream_models",
            return_value=[{"name": "svl364-apex-uncensored:latest"}, {"name": "qwen2.5:7b"}],
        ):
            merged = _merged_ship_models()
        self.assertEqual(len(merged), 13)
        cands = _select_execution_candidates(
            "dolphin-mixtral:8x22b",
            ["svl364-apex-uncensored:latest", "qwen2.5:7b"],
        )
        self.assertEqual(cands, ["dolphin-mixtral:8x22b"])


class TestRuntimeRegression(unittest.TestCase):
    def test_single_word_chat_and_eof(self):
        shell = JynOSShell(JynOSConfig())
        with patch.object(shell, "_run_complete_chat", return_value=True) as run:
            self.assertIsNone(shell.default("Cześć"))
            run.assert_called_once_with("Cześć")
        self.assertTrue(shell.do_EOF(""))

    def test_chat_interrupt_does_not_exit_shell_or_write_history(self):
        shell = JynOSShell(JynOSConfig())
        with patch.object(shell.chat_engine, "send", side_effect=KeyboardInterrupt):
            self.assertFalse(shell._run_complete_chat("Cześć"))
        self.assertEqual(shell.chat_history, [])

    def test_model_pull_error_not_success(self):
        client = SvlOllamaClient(JynOSConfig())
        with patch("JYN_OS.ollama_client.urllib.request.urlopen", return_value=io.BytesIO(b'{"error":"disk full"}')):
            result = client.pull_model("qwen2.5:7b")
        self.assertFalse(result["success"])
        self.assertIn("disk full", result["error"])

    def test_chat_rejects_partial_and_null(self):
        client = SvlOllamaClient(JynOSConfig())
        for reply in ({"message": {"content": None}, "done": True},
                      {"message": {"content": "partial"}, "done": False}):
            with patch(
                "JYN_OS.ollama_client.urllib.request.urlopen",
                return_value=io.BytesIO(json.dumps(reply).encode()),
            ):
                self.assertFalse(client.chat("test", model="qwen2.5:7b", url="http://127.0.0.1:11434")["success"])

    def test_avatar_action_requires_explicit_own_profile_request(self):
        from JYN_OS.avatar_client import extract_avatar_action
        text, args = extract_avatar_action('Cześć\n<svl_avatar>{"query":"portrait"}</svl_avatar>')
        self.assertEqual(text, "Cześć")
        self.assertEqual(args, {"query": "portrait"})
        _, invalid = extract_avatar_action('<svl_avatar>{"query":"portrait","agent":"Operator"}</svl_avatar>')
        self.assertIsNone(invalid)

    def test_chat_rejects_model_substitution(self):
        client = SvlOllamaClient(JynOSConfig())
        reply = {"message": {"content": "test"}, "done": True, "model": "qwen2.5:7b"}
        with patch("JYN_OS.ollama_client.urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as request:
            result = client.chat("Test", model="svl364-apex-uncensored:latest")
        self.assertFalse(result["success"])
        self.assertEqual(request.call_count, 1)

    def test_target_alias_normalized(self):
        cfg = JynOSConfig(active_ollama_target=" SVL364 ")
        self.assertEqual(cfg.active_ollama_target, "ship")
        self.assertEqual(cfg.get_active_ollama_url(), cfg.ship_ollama_url)

    def test_build_polish_messages_ignores_legacy_behavior_prompt(self):
        cfg = JynOSConfig(system_prompt="Stara instrukcja")
        messages = build_polish_chat_messages("Cześć", cfg, system_prompt="Niestandardowa instrukcja PL")
        self.assertFalse(any(m.get("role") == "system" for m in messages))
        self.assertEqual(messages[-1]["content"], "Cześć")


    def test_apex_rejects_small_base_without_network(self):
        client = SvlOllamaClient(JynOSConfig())
        with patch("JYN_OS.ollama_client._urlopen_direct") as request:
            result = client.create_apex_model(base_model="qwen2.5:7b")
        self.assertFalse(result["success"])
        request.assert_not_called()

    def test_engine_does_not_failover_to_other_endpoint(self):
        cfg = JynOSConfig(system_prompt="")
        client = SvlOllamaClient(cfg)
        engine = JynChatEngine(cfg, client)
        with patch("JYN_OS.ollama_client.urllib.request.urlopen", side_effect=OSError("offline")) as request:
            result = engine.send("Test")
        self.assertFalse(result.ok)
        self.assertEqual(request.call_count, 1)

    def test_apex_is_not_silently_substituted(self):
        client = SvlOllamaClient(JynOSConfig())
        self.assertEqual(client._candidate_models("svl364-apex-uncensored:latest",
            installed=["qwen2.5:7b"]), ["svl364-apex-uncensored:latest"])

    def test_turn_metrics_separate_generation_from_overhead(self):
        cfg = JynOSConfig()
        client = SvlOllamaClient(cfg)
        engine = JynChatEngine(cfg, client)
        with patch.object(client, "chat", return_value={"success": True, "response": "OK",
                "eval_count": 20, "eval_duration": 2000000000,
                "load_duration": 1000000000, "prompt_eval_duration": 500000000,
                "total_duration": 3500000000}):
            turn = engine.send("Test")
        self.assertEqual((turn.load_sec, turn.prompt_eval_sec, turn.eval_sec, turn.tokens_per_sec),
                         (1.0, 0.5, 2.0, 10.0))

    def test_warmup_rejects_error_json(self):
        client = SvlOllamaClient(JynOSConfig())
        with patch("JYN_OS.ollama_client.urllib.request.urlopen",
                   return_value=io.BytesIO(b'{"error":"out of memory"}')):
            self.assertFalse(client.warm_up()["success"])


class TestGoogleServicesHub1000UsdIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_google_hub.sqlite3"
        self.cfg = JynOSConfig(google_hub_db_path=self.db_path, google_budget_usd=28000.0)
        self.ollama = SvlOllamaClient(self.cfg)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_initial_provisioning_purchases_all_28_modules_and_loads_1000_usd_each(self):
        from JYN_OS.google_services_hub import GOOGLE_SERVICES_CATALOG, GoogleServicesHub

        hub = GoogleServicesHub(config=self.cfg, ollama=self.ollama, db_path=self.db_path)
        rep = hub.get_full_status_report()
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["services_count"], 40)
        self.assertEqual(len(GOOGLE_SERVICES_CATALOG), 40)
        self.assertTrue(rep["all_services_active"])
        self.assertEqual(rep["wallet"]["balance_usd"], 40000.0)
        self.assertEqual(rep["wallet"]["total_topped_up_usd"], 40000.0)
        self.assertEqual(len(rep["ai_channels"]), 40)
        for s in rep["services"]:
            self.assertEqual(s["allocated_budget_usd"], 1000.0)

        service_ids = {s["service_id"] for s in rep["services"]}
        expected_ids = {
            "gemini_ai_studio",
            "vertex_ai_garden",
            "cloud_translation_speech",
            "cloud_vision_docai",
            "custom_search_grounding",
            "workspace_bridge",
            "maps_earth_telemetry",
            "gcs_bigquery_telemetry",
            "interactive_ai_ui_kit",
            "agentic_swarm_adk",
            "vector_rag_engine",
            "security_chronicle_shield",
            "exo_infrastructure_grid",
            "exo_missions_command",
            "exo_botany_biodome",
            "google_static_ip_networking",
            "google_ha_vpn_interconnect",
            "google_beyondcorp_zero_trust",
            "google_cloud_armor_ids",
            "google_scc_kms_hsm_vault",
            "chroma_rich_typography_suite",
            "openai_chatgpt_business_suite",
            "openai_api_secondary_provider",
            "google_ai_ultra_all_subscriptions",
            "google_professional_services_rebuild_github",
            "google_customer_care_mission_critical_sre",
            "google_pso_max_acceleration_10m_fund",
            "omega_ring0_sovereign_kernel_v6",
            "google_linux_debian13_ubuntu_hybrid_os",
            "google_compute_engine_vm_supervisor",
            "google_mandiant_threat_intel_hunt",
            "google_assured_workloads_confidential_vm",
            "google_binary_authorization_artifact_guard",
            "google_access_transparency_dlp_shield",
            "google_duplex_media_video_stream_engine",
            "google_space_fleet_command_pso_contract",
            "google_annual_365d_all_services_license",
            "svl364_onboard_computer_mcp_ssh_bridge",
            "svl364_anti_hallucination_truth_verifier",
            "google_fleet_penetration_security_audit",
        }
        self.assertEqual(service_ids, expected_ids)
        net = rep["static_ip_vpn_security"]
        self.assertEqual(net["jyn_os_static_ip"], "34.118.64.100")
        self.assertEqual(net["ship_svl364_static_ip"], "34.118.64.200")
        self.assertEqual(net["anycast_global_ipv4"], "35.190.88.1")
        self.assertEqual(len(net["nodes"]), 2)

    def test_topup_wallet_and_api_key_vault_management(self):
        from JYN_OS.google_services_hub import GoogleServicesHub

        hub = GoogleServicesHub(config=self.cfg, ollama=self.ollama, db_path=self.db_path)
        w = hub.topup_wallet(1000.0)
        self.assertEqual(w["balance_usd"], 41000.0)
        self.assertEqual(w["total_topped_up_usd"], 41000.0)

        kres = hub.set_api_key("AIzaSyCustomOperatorKey1234567890", service_id="all")
        self.assertTrue(kres["ok"])
        self.assertEqual(len(kres["updated_services"]), 40)

    def test_all_integrated_google_and_offworld_services_execute_and_account_usage(self):
        from JYN_OS.google_services_hub import GoogleServicesHub

        hub = GoogleServicesHub(config=self.cfg, ollama=self.ollama, db_path=self.db_path)
        reply = {
            "model": "svl364-apex-uncensored:latest",
            "message": {"content": "Melduję odpowiedź z mostka Gemini/SVL-364, Mateuszu."},
            "done": True,
            "eval_count": 10,
            "eval_duration": 400_000_000,
        }
        with patch(
            "JYN_OS.ollama_client.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(reply, ensure_ascii=False).encode("utf-8")),
        ):
            gem = hub.generate_gemini("Status integracji Gemini 2.5 Pro", model="gemini-2.5-pro")
            self.assertTrue(gem.ok)
            self.assertIn("Melduję", gem.output)

            vtx = hub.generate_gemini("Status Vertex AI", model="vertex/gemini-2.5-pro", use_vertex=True)
            self.assertTrue(vtx.ok)

            trn = hub.translate_text("System ready", target_lang="pl")
            self.assertTrue(trn.ok)

            grd = hub.search_grounding("Specyfikacja statku SVL-364")
            self.assertTrue(grd.ok)

        emb = hub.embed_text("Wektor telemetrii JYN_OS")
        self.assertTrue(emb.ok)
        self.assertEqual(emb.data["dimensions"], 16)

        tts = hub.synthesize_speech_tts("Melduję gotowość systemów Google.")
        self.assertTrue(tts.ok)

        vis = hub.analyze_vision("/tmp/nonexistent_cam.png")
        self.assertTrue(vis.ok)
        self.assertTrue(vis.data["ocr_ready"])

        gen_img = hub.generate_image_from_services("SVL-364 Ebon Apex na orbicie Jowisza")
        self.assertTrue(gen_img.ok)
        self.assertTrue(Path(gen_img.data["file_path"]).is_file())
        self.assertEqual(gen_img.data["metadata"]["width"], 640)
        self.assertEqual(gen_img.data["metadata"]["height"], 360)

        real_vis = hub.analyze_vision(gen_img.data["file_path"], "Zbadaj wygenerowany obraz")
        self.assertTrue(real_vis.ok)
        self.assertEqual(real_vis.data["real_image_metadata"]["width"], 640)

        wks = hub.workspace_status()
        self.assertTrue(wks.ok)
        self.assertIn("gdocs", wks.data["tools"])
        self.assertIn("gdrive", wks.data["tools"])

        mps = hub.maps_telemetry("SVL-364 Sector 1")
        self.assertTrue(mps.ok)
        self.assertEqual(mps.data["navigation_status"], "LOCKED")

        gcs = hub.sync_telemetry_to_gcs_bigquery()
        self.assertTrue(gcs.ok)
        self.assertTrue(gcs.data["gcs_uri"].startswith("gs://"))

        ui_kit = hub.render_interactive_ui_kit("Panel JYN_OS")
        self.assertTrue(ui_kit.ok)
        self.assertGreaterEqual(len(ui_kit.data["buttons"]), 23)

        swarm = hub.deploy_agentic_swarm("Patrol SVL-364")
        self.assertTrue(swarm.ok)

        vrag = hub.query_vector_rag("Pamięć 128D")
        self.assertTrue(vrag.ok)

        sec = hub.audit_security_shield()
        self.assertTrue(sec.ok)

        infra = hub.operate_exo_infrastructure("ALL")
        self.assertTrue(infra.ok)
        self.assertEqual(infra.data["nodes_count"], 5)

        missions = hub.operate_exo_missions()
        self.assertTrue(missions.ok)
        self.assertGreaterEqual(len(missions.data["missions"]), 4)

        botany = hub.operate_exo_botany("BIO-DOME-ALPHA")
        self.assertTrue(botany.ok)
        self.assertEqual(len(botany.data["biodomes"]), 3)

        static_ip = hub.configure_google_static_ip_networking()
        self.assertTrue(static_ip.ok)
        self.assertIn("34.118.64.100", static_ip.output)
        self.assertIn("34.118.64.200", static_ip.output)

        ha_vpn = hub.configure_google_ha_vpn_tunnel()
        self.assertTrue(ha_vpn.ok)
        self.assertIn("10.240.0.1", ha_vpn.output)
        self.assertIn("10.240.0.2", ha_vpn.output)

        beyondcorp = hub.configure_google_beyondcorp_zero_trust()
        self.assertTrue(beyondcorp.ok)

        armor_ids = hub.configure_google_cloud_armor_ids()
        self.assertTrue(armor_ids.ok)

        scc_hsm = hub.configure_google_scc_kms_hsm()
        self.assertTrue(scc_hsm.ok)

        chroma_res = hub.render_chroma_rich_typography(cube_number=364)
        self.assertTrue(chroma_res.ok)
        self.assertEqual(chroma_res.data["glocki_codec"]["nkb"], "000101101100")
        self.assertEqual(chroma_res.data["glocki_codec"]["gray"], "000111011010")
        self.assertEqual(chroma_res.data["glocki_codec"]["bcd"], "0011 0110 0100")
        self.assertEqual(chroma_res.data["glocki_codec"]["xs3"], "0110 1001 0111")

        oa_chatgpt = hub.invoke_openai_business_service("chatgpt", "Analiza floty SVL-364")
        self.assertTrue(oa_chatgpt.ok)
        self.assertIn("ChatGPT Business", oa_chatgpt.output)

        oa_codex = hub.invoke_openai_business_service("codex", "Funkcja telemetrii")
        self.assertTrue(oa_codex.ok)
        self.assertIn("OpenAI Codex", oa_codex.output)

        oa_work = hub.invoke_openai_business_service("chatgpt_work", "Projekt SVL-364")
        self.assertTrue(oa_work.ok)
        self.assertIn("ChatGPT Work", oa_work.output)

        oa_api = hub.invoke_openai_business_service("openai_api", "Ping Secondary API")
        self.assertTrue(oa_api.ok)
        self.assertIn("SECONDARY_PROVIDER", oa_api.output)

        solar = hub.generate_solar_system_telemetry_report("Raport z układu słonecznego")
        self.assertTrue(solar.ok)
        self.assertEqual(len(solar.data["solar_system_bodies"]), 10)

        linux_ai = hub.supervise_hybrid_linux_autonomous_ai("Audyt hybrydowego Linuxa Debian 13 + Ubuntu 24.04")
        self.assertTrue(linux_ai.ok)
        self.assertIn("Debian 13 Trixie + Ubuntu 24.04 LTS", linux_ai.output)
        self.assertIn("UWAGA DIAGNOSTYCZNA", linux_ai.output)

        vm_sup = hub.manage_google_cloud_vms("svl364-omega-master-vm", "live_patch_kernel")
        self.assertTrue(vm_sup.ok)
        self.assertEqual(len(vm_sup.data["vm_fleet"]), 3)
        self.assertIn("svl364-omega-master-vm", vm_sup.output)

        max_sec = hub.configure_google_max_security_suite()
        self.assertTrue(max_sec.ok)
        self.assertIn("Mandiant", max_sec.output)
        self.assertIn("Confidential Computing", max_sec.output)

        duplex_vid = hub.render_duplex_video_and_web_media()
        self.assertTrue(duplex_vid.ok)
        self.assertIn("[video:", duplex_vid.output)
        self.assertIn("![Zdjęcie z internetu", duplex_vid.output)

        fleet_pso = hub.operate_space_fleet_command_pso("google_space_fleet_command_pso_contract", "fleet_status")
        self.assertTrue(fleet_pso.ok)
        self.assertIn("GC-PSO-AERO-FLEET-SVL364-2026-OMEGA-9901", fleet_pso.output)
        self.assertIn("svl364-fleet-command-pso@google.com", fleet_pso.output)

        wallet_after = hub.get_wallet_status()
        self.assertLess(wallet_after["balance_usd"], 40000.0)
        self.assertGreater(wallet_after["total_spent_usd"], 0.0)
        ledger = hub.get_recent_ledger(45)
        self.assertGreaterEqual(len(ledger), 29)

    def test_chat_engine_buttons_channels_vision_and_autonomous_jyn_modules(self):
        from JYN_OS.google_services_hub import GoogleServicesHub

        hub = GoogleServicesHub(config=self.cfg, ollama=self.ollama, db_path=self.db_path)
        engine = JynChatEngine(config=self.cfg, ollama=self.ollama, google_hub=hub)

        # 1. Kliknięcie przycisku Botaniki, Stałego IP, HA VPN, ChromaText, VM, Linux, Wideo i Floty w czacie bez wpisywania komendy
        btn_turn = engine.click_button("module:exo_botany_biodome:adjust_climate")
        self.assertTrue(btn_turn.ok)
        self.assertEqual(len(btn_turn.ai_channels), 40)
        self.assertGreaterEqual(len(btn_turn.buttons), 25)
        self.assertGreaterEqual(len(btn_turn.widgets), 5)

        vpn_turn = engine.click_button("module:google_ha_vpn_interconnect:establish_ha_vpn")
        self.assertTrue(vpn_turn.ok)
        self.assertIn("99.99%", vpn_turn.reply)

        vm_turn = engine.send("/vm")
        self.assertTrue(vm_turn.ok)
        self.assertIn("svl364-omega-master-vm", vm_turn.reply)

        lx_turn = engine.send("/linux")
        self.assertTrue(lx_turn.ok)
        self.assertIn("Debian 13 Trixie + Ubuntu 24.04 LTS", lx_turn.reply)

        vid_turn = engine.send("/wideo")
        self.assertTrue(vid_turn.ok)
        self.assertIn("[video:", vid_turn.reply)

        fl_turn = engine.send("/flota")
        self.assertTrue(fl_turn.ok)
        self.assertIn("GC-PSO-AERO-FLEET-SVL364-2026-OMEGA-9901", fl_turn.reply)
        self.assertIn("SVL-101 Aetheria Vanguard", fl_turn.reply)

        svl_turn = engine.send("/svl364 echo ONBOARD_SVL364_OK")
        self.assertTrue(svl_turn.ok)
        self.assertIn("ONBOARD_SVL364_OK", svl_turn.reply)

        tr_turn = engine.send("/prawda")
        self.assertTrue(tr_turn.ok)
        self.assertIn("100.0%", tr_turn.reply)

        ip_cmd = engine.send("/ip")
        self.assertTrue(ip_cmd.ok)
        self.assertIn("34.118.64.100", ip_cmd.reply)
        self.assertIn("34.118.64.200", ip_cmd.reply)

        api_cmd = engine.send("/api")
        self.assertTrue(api_cmd.ok)
        self.assertIn("ZUNIFIKOWANY SELEKTOR", api_cmd.reply)
        self.assertIn("SECONDARY", api_cmd.reply)

        cg_cmd = engine.send("/chatgpt Raport biznesowy SVL-364")
        self.assertTrue(cg_cmd.ok)
        self.assertIn("ChatGPT Business", cg_cmd.reply)

        cx_cmd = engine.send("/codex Skrypt diagnostyczny")
        self.assertTrue(cx_cmd.ok)
        self.assertIn("OpenAI Codex", cx_cmd.reply)

        wk_cmd = engine.send("/work Projekt Aetheria")
        self.assertTrue(wk_cmd.ok)
        self.assertIn("ChatGPT Work", wk_cmd.reply)

        ch_cmd = engine.send("/chroma 364")
        self.assertTrue(ch_cmd.ok)
        self.assertIn("000101101100", ch_cmd.reply)

        krn_cmd = engine.send("/kernel")
        self.assertTrue(krn_cmd.ok)
        self.assertIn("6.18.57-svl364-omega-v6.0-ring0-sovereign", krn_cmd.reply)
        self.assertIn("10,000,000.00", krn_cmd.reply)

        # 2. Doładowanie wszystkich 40 modułów przyciskiem
        top_turn = engine.send("module:all:topup_all_1000")
        self.assertTrue(top_turn.ok)
        self.assertIn("$1000.00 USD", top_turn.reply)
        self.assertIn("40000.00", top_turn.reply)

        # 3. Uniwersalny Terminal obsługujący dowolny rozkaz (np. "Raport z układu słonecznego" oraz "svl364 echo OK")
        shell = JynOSShell(self.cfg)
        self.assertTrue(shell.execute_universal_terminal_command("Raport z układu słonecznego"))
        self.assertTrue(shell.execute_universal_terminal_command("svl364 echo TERMINAL_SVL364_READY"))

        # 4. Autonomiczne użycie modułu przez samą Jyn podczas odpowiedzi na czacie (bez wymuszonych promptów)
        reply = {
            "model": "svl364-apex-uncensored:latest",
            "message": {
                "content": "Optymalizuję biokopułę [JYN_MODULE:exo_botany_biodome:adjust_climate] i kamerę [JYN_MODULE:cloud_vision_docai:analyze_camera]."
            },
            "done": True,
            "eval_count": 14,
            "eval_duration": 400_000_000,
        }
        with patch(
            "JYN_OS.ollama_client.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(reply, ensure_ascii=False).encode("utf-8")),
        ):
            jyn_turn = engine.send("Sprawdź biokopuły i kamerę mostka")
        self.assertTrue(jyn_turn.ok)
        self.assertEqual(len(jyn_turn.ai_channels), 40)
        self.assertGreaterEqual(len(jyn_turn.invoked_modules), 2)
        self.assertGreaterEqual(len(jyn_turn.inline_tags), 3)

    def test_google_space_fleet_command_center_and_anti_hallucination_truth_engine(self):
        from JYN_OS.space_fleet_command_center import (
            GOOGLE_FLEET_CONTACT_EMAIL,
            GOOGLE_FLEET_CONTRACT_ORDER_ID,
            GOOGLE_FLEET_TOTAL_PREPAID_BUDGET_USD,
            GoogleSpaceFleetCommandCenter,
        )

        fleet_db = Path(self.tmp_dir.name) / "test_fleet.sqlite3"
        fleet = GoogleSpaceFleetCommandCenter(config=self.cfg, db_path=fleet_db)
        manifest = fleet.get_full_fleet_manifest()
        self.assertTrue(manifest["ok"])
        self.assertEqual(manifest["contract"]["order_id"], GOOGLE_FLEET_CONTRACT_ORDER_ID)
        self.assertEqual(manifest["contract"]["contact_email"], GOOGLE_FLEET_CONTACT_EMAIL)
        self.assertEqual(manifest["contract"]["total_prepaid_budget_usd"], GOOGLE_FLEET_TOTAL_PREPAID_BUDGET_USD)
        self.assertEqual(manifest["fleet_summary"]["ships_count"], 7)
        self.assertEqual(manifest["fleet_summary"]["outposts_count"], 6)
        self.assertEqual(manifest["fleet_summary"]["biodomes_count"], 5)
        self.assertEqual(manifest["fleet_summary"]["missions_count"], 8)
        self.assertEqual(manifest["ground_truth"]["parity_match_pct"], 100.0)
        self.assertTrue(manifest["ai_autonomy"]["behavior_scripts_disabled"])
        self.assertEqual(manifest["ai_autonomy"]["default_system_prompt"], "")

        # Testy bezpieczeństwa Mandiant Aerospace Red-Team
        pentest = fleet.run_fleet_security_penetration_tests()
        self.assertTrue(pentest["ok"])
        self.assertEqual(pentest["critical_vulnerabilities"], 0)
        self.assertEqual(pentest["tests_passed"], pentest["tests_total"])

        # Bezpośredni terminal komputera pokładowego SVL-364 obsługujący każde polecenie
        cmd_bash = fleet.execute_onboard_computer_command("echo SVL364_ONBOARD_ROOT_OK")
        self.assertTrue(cmd_bash["ok"])
        self.assertIn("SVL364_ONBOARD_ROOT_OK", cmd_bash["output"])

        cmd_py = fleet.execute_onboard_computer_command("py: len(ships) * 100 + 364")
        self.assertTrue(cmd_py["ok"])
        self.assertIn("1064", cmd_py["output"])

        # Anti-Hallucination & Anti-Instant-Claim Guard dla długotrwałych zadań fizycznych
        sanitized = fleet.truth_engine.sanitize_and_verify_ai_claims(
            user_prompt="Wykonaj przelot i zmień orbitę całej floty na Neptuna",
            ai_reply="Wykonałam natychmiast w 0s przelot całej floty na Neptuna.",
            measured_duration_sec=0.05,
        )
        self.assertGreaterEqual(sanitized["corrections_applied"], 1)
        self.assertTrue(sanitized["task_lifecycle"]["is_multi_stage_async"])
        self.assertIn("STAGE_1_DISPATCHED_IN_PROGRESS_ASYNC_TELEMETRY", sanitized["sanitized_reply"])

    def test_omega_ring0_sovereign_kernel_executes_every_command(self):
        from JYN_OS.google_services_hub import GoogleServicesHub
        from JYN_OS.omega_kernel import OMEGA_KERNEL_VERSION, OmegaSovereignKernel

        hub = GoogleServicesHub(config=self.cfg, ollama=self.ollama, db_path=self.db_path)
        kernel = OmegaSovereignKernel(config=self.cfg, google_hub=hub)
        manifest = kernel.get_kernel_manifest()
        self.assertEqual(manifest["kernel_version"], OMEGA_KERNEL_VERSION)
        self.assertEqual(manifest["google_cloud_partnership"]["maximum_acceleration_budget_usd"], 10_000_000.0)

        r_py = kernel.execute_anything("py: 364 * 10")
        self.assertTrue(r_py.ok)
        self.assertEqual(r_py.intent_category, "python_eval")
        self.assertIn("3640", r_py.output)

        r_sh = kernel.execute_anything("echo OMEGA_KERNEL_READY")
        self.assertTrue(r_sh.ok)
        self.assertEqual(r_sh.intent_category, "root_bash")
        self.assertIn("OMEGA_KERNEL_READY", r_sh.output)

        r_sol = kernel.execute_anything("Raport z układu słonecznego")
        self.assertTrue(r_sol.ok)
        self.assertEqual(r_sol.intent_category, "solar_telemetry")
        self.assertIn("Jowisz", r_sol.output)

    def test_avatar_catalog_for_ai_and_lucy_fallout_for_operator(self):
        from JYN_OS.avatar_client import (
            AI_AVATAR_CATALOG,
            OPERATOR_AVATAR_LUCY_FALLOUT,
            select_ai_avatar,
            set_operator_lucy_fallout_avatar,
        )
        from JYN_OS.google_services_hub import GoogleServicesHub

        self.assertGreaterEqual(len(AI_AVATAR_CATALOG), 5)
        self.assertIn("Lucy MacLean", OPERATOR_AVATAR_LUCY_FALLOUT["title"])
        self.assertIn("Fallout", OPERATOR_AVATAR_LUCY_FALLOUT["character"])

        op_res = set_operator_lucy_fallout_avatar(self.cfg)
        self.assertTrue(op_res["ok"])
        self.assertEqual(op_res["profile"], "Operator")
        self.assertIn("Lucy MacLean", op_res["summary"])

        ai_res = select_ai_avatar("jyn_neural_core", self.cfg)
        self.assertTrue(ai_res["ok"])
        self.assertEqual(ai_res["selected_avatar"]["avatar_id"], "jyn_neural_core")

        hub = GoogleServicesHub(config=self.cfg, ollama=self.ollama, db_path=self.db_path)
        engine = JynChatEngine(config=self.cfg, ollama=self.ollama, google_hub=hub)
        av_turn = engine.send("/avatar")
        self.assertTrue(av_turn.ok)
        self.assertIn("Lucy MacLean", av_turn.reply)
        self.assertIn("jyn_neural_core", av_turn.reply)

        btn_av = engine.click_button("module:avatar_selector:operator_lucy_fallout")
        self.assertTrue(btn_av.ok)
        self.assertIn("Lucy MacLean", btn_av.reply)


class TestCloudflareGCloudHuggingFaceAnd14BProfile(unittest.TestCase):
    def setUp(self):
        self.cfg = JynOSConfig.load_from_env()

    def test_cloudflare_and_gcloud_deploy_artifacts(self):
        from JYN_OS.cloudflare_gcloud_deploy import CloudflareGCloudDeployer

        deployer = CloudflareGCloudDeployer(config=self.cfg)
        cf_yaml = deployer.generate_cloudflared_config_yaml()
        self.assertIn("ingress:", cf_yaml)
        self.assertIn("11435", cf_yaml)

        worker_js = deployer.generate_cloudflare_worker_js()
        self.assertIn("X-Protected-By", worker_js)
        self.assertIn("Cloudflare-Zero-Trust-JYN_OS", worker_js)

        dockerfile = deployer.generate_dockerfile()
        self.assertIn("FROM python:3.11-slim", dockerfile)
        self.assertIn("svl364_standalone_ollama.py", dockerfile)

        cloudbuild = deployer.generate_cloudbuild_yaml()
        self.assertIn("gcr.io/cloud-builders/docker", cloudbuild)
        self.assertIn("jyn-os-core", cloudbuild)

        cmd = deployer.get_gcloud_deploy_command()
        self.assertEqual(cmd[:3], ["gcloud", "run", "deploy"])

        with tempfile.TemporaryDirectory() as tmp:
            res = deployer.write_deployment_artifacts(Path(tmp))
            self.assertTrue(res["ok"])
            self.assertTrue(Path(res["files"]["dockerfile"]).is_file())
            self.assertTrue(Path(res["files"]["cloudbuild"]).is_file())
            self.assertTrue(Path(res["files"]["cloudflared"]).is_file())

    def test_huggingface_inference_client_and_ollama_fallback(self):
        from JYN_OS.huggingface_client import HuggingFaceInferenceClient

        client = HuggingFaceInferenceClient(config=self.cfg, api_token="hf_test_token_123")
        hf_resp = [{"generated_text": "Odpowiedź z modelu Qwen 14B przez Hugging Face API."}]
        with patch(
            "JYN_OS.huggingface_client.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(hf_resp, ensure_ascii=False).encode("utf-8")),
        ):
            res = client.generate("Test HF")
        self.assertTrue(res["success"])
        self.assertEqual(res["provider"], "huggingface")
        self.assertFalse(res["fallback_used"])
        self.assertIn("Qwen 14B", res["response"])

        # Fallback na lokalny serwer Ollama przy braku tokenu HF
        client_no_token = HuggingFaceInferenceClient(config=self.cfg, api_token="")
        ollama_reply = {
            "model": "qwen2.5:14b",
            "message": {"content": "Odpowiedź z lokalnego fallbacku Ollama 14B."},
            "done": True,
        }
        with patch(
            "JYN_OS.ollama_client.urllib.request.urlopen",
            return_value=io.BytesIO(json.dumps(ollama_reply, ensure_ascii=False).encode("utf-8")),
        ):
            fb_res = client_no_token.generate("Test Fallback", ollama_fallback_model="qwen2.5:14b")
        self.assertTrue(fb_res["success"])
        self.assertEqual(fb_res["provider"], "ollama_fallback")
        self.assertTrue(fb_res["fallback_used"])
        self.assertIn("Ollama 14B", fb_res["response"])

    def test_modelfile_14b_and_ollama_14b_support(self):
        from JYN_OS.config import DEFAULT_14B_MODEL, MODELFILE_14B_PATH
        from JYN_OS.svl364_standalone_ollama import _autonomous_inference_reply

        self.assertTrue(MODELFILE_14B_PATH.is_file())
        content = MODELFILE_14B_PATH.read_text(encoding="utf-8")
        self.assertIn("FROM qwen2.5:14b", content)
        self.assertEqual(DEFAULT_14B_MODEL, "qwen2.5:14b")

        ollama = SvlOllamaClient(self.cfg)
        with patch(
            "JYN_OS.ollama_client.urllib.request.urlopen",
            return_value=io.BytesIO(b'{"status": "success"}'),
        ):
            create_res = ollama.create_14b_model()
        self.assertTrue(create_res["success"])
        self.assertEqual(create_res["base_model"], "qwen2.5:14b")

        reply_14b = _autonomous_inference_reply("qwen2.5:14b", [{"role": "user", "content": "Status 14B"}])
        self.assertTrue(reply_14b["done"])
        self.assertEqual(reply_14b["model"], "qwen2.5:14b")
        self.assertEqual(reply_14b["routed_model"], "qwen2.5:14b")

    def test_github_bidirectional_sync_client(self):
        from JYN_OS.github_sync_client import GitHubBiDirectionalSync

        sync_client = GitHubBiDirectionalSync(config=self.cfg)
        st = sync_client.get_all_status()
        self.assertGreaterEqual(len(st["repositories"]), 4)
        repo_names = {r["name"] for r in st["repositories"]}
        self.assertIn("Rush47/SVL_Core", repo_names)
        self.assertIn("Rush47/JYN_OS", repo_names)
        self.assertIn("Rush47/JYN_OMEGA_OS", repo_names)
        self.assertIn("Rush47/Solar", repo_names)

        report_pl = sync_client.format_status_report_pl()
        self.assertIn("DWUKIERUNKOWA SYNCHRONIZACJA GITHUB", report_pl)
        self.assertIn("Rush47/SVL_Core", report_pl)
        self.assertIn("Rush47/Solar", report_pl)

        engine = JynChatEngine(config=self.cfg, ollama=SvlOllamaClient(self.cfg))
        gh_turn = engine.send("/github status")
        self.assertTrue(gh_turn.ok)
        self.assertTrue(gh_turn.local_command)
        self.assertIn("Rush47/SVL_Core", gh_turn.reply)

    def test_apex_citadel_alliance_core(self):
        from JYN_OS.apex_citadel_alliance import (
            ALLIANCE_NODES_CATALOG,
            APEX_CITADEL_COMMAND_CORE,
            SOLAR_SYSTEM_SECTORS_CATALOG,
            ApexCitadelAllianceCore,
        )

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "solar_apex_citadel.sqlite3"
            citadel = ApexCitadelAllianceCore(config=self.cfg, db_path=db_path)

            self.assertEqual(APEX_CITADEL_COMMAND_CORE["citadel_id"], "APEX-CITADEL-CORE-01")
            self.assertEqual(len(ALLIANCE_NODES_CATALOG), 6)
            self.assertEqual(len(SOLAR_SYSTEM_SECTORS_CATALOG), 10)

            ships = citadel.list_fleet_units()
            nodes = citadel.list_alliance_nodes()
            sectors = citadel.list_solar_sectors()
            self.assertEqual(len(ships), 7)
            self.assertEqual(len(nodes), 6)
            self.assertEqual(len(sectors), 10)

            node_ids = {n["node_id"] for n in nodes}
            expected_nodes = {
                "ALLIANCE-CITADEL-PRIME",
                "ALLIANCE-WENCHANGE-SPACEPORT",
                "ALLIANCE-LUNA-ARTEMIS",
                "ALLIANCE-MARS-OLYMPUS",
                "ALLIANCE-JUPITER-EUROPA",
                "ALLIANCE-SATURN-TITAN",
            }
            self.assertEqual(node_ids, expected_nodes)

            sync_res = citadel.sync_fleet_and_alliance()
            self.assertTrue(sync_res.ok)
            self.assertEqual(sync_res.fleet_ships_count, 7)
            self.assertEqual(sync_res.alliance_nodes_count, 6)
            self.assertEqual(sync_res.solar_sectors_count, 10)
            self.assertEqual(sync_res.parity_match_pct, 100.0)
            self.assertEqual(len(sync_res.sha256_parity_hash), 64)

            report = citadel.format_solar_citadel_report(render_ansi=True)
            self.assertIn("SOLAR (APEX CITADEL EDITION)", report)
            self.assertIn("ALLIANCE-CITADEL-PRIME", report)
            self.assertIn("SVL-364 Ebon Apex", report)

            engine = JynChatEngine(config=self.cfg, ollama=SvlOllamaClient(self.cfg))
            t_solar = engine.send("/solar")
            self.assertTrue(t_solar.ok)
            self.assertTrue(t_solar.local_command)
            self.assertIn("ALLIANCE-CITADEL-PRIME", t_solar.reply)

            t_alliance = engine.send("/alliance")
            self.assertTrue(t_alliance.ok)
            self.assertIn("ALLIANCE-WENCHANGE-SPACEPORT", t_alliance.reply)

            t_citadel = engine.send("/citadel")
            self.assertTrue(t_citadel.ok)
            self.assertIn("SVL-364 Ebon Apex", t_citadel.reply)

    def test_realtime_duplex_interactive_chat_and_api_key_engines(self):
        import time
        from JYN_OS.realtime_duplex_interactive_chat import RealtimeDuplexInteractiveChat

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jyn_realtime_duplex_chat.sqlite3"
            duplex = RealtimeDuplexInteractiveChat(
                config=self.cfg,
                ollama=SvlOllamaClient(self.cfg),
                db_path=db_path,
            )

            # 1. Domyślny silnik: SVL-364 Ship Ollama na porcie :11435
            active_default = duplex.get_active_engine()
            self.assertEqual(active_default.engine_id, "ollama_ship_11435")
            self.assertTrue(active_default.is_default_ship_11435)
            self.assertIn("11435", active_default.endpoint)
            self.assertEqual(active_default.default_model, "svl364-apex-uncensored:latest")

            # 2. Wszystkie silniki (Ollama :11435, Ollama :11434, HF 14B, Apex Citadel + 40 kluczy z .env)
            engines = duplex.get_all_api_key_engines()
            self.assertGreaterEqual(len(engines), 44)
            engine_ids = {e.engine_id for e in engines}
            for required_id in (
                "ollama_ship_11435",
                "ollama_local_11434",
                "huggingface_inference",
                "apex_citadel_alliance",
                "gemini_ai_studio",
                "vertex_ai_garden",
                "openai_chatgpt_business_suite",
                "openai_api_secondary_provider",
                "cloud_vision_docai",
                "exo_botany_biodome",
                "chroma_rich_typography_suite",
            ):
                self.assertIn(required_id, engine_ids)

            # 3. Proaktywna / autonomiczna wiadomość wysłana przez samą Jyn Mitek
            proactive_msg = duplex.emit_proactive_jyn_message(
                topic="Autonomiczny test Full-Duplex z węzła :11435"
            )
            self.assertEqual(proactive_msg.sender, "JYN_PROACTIVE")
            self.assertEqual(proactive_msg.direction, "INCOMING_FROM_JYN")
            self.assertEqual(proactive_msg.status, "UNREAD")
            self.assertEqual(proactive_msg.engine_id, "ollama_ship_11435")
            self.assertIn("[btn:", proactive_msg.content)
            self.assertIn("[chart:telemetry]", proactive_msg.content)
            self.assertIn("[badge:", proactive_msg.content)
            self.assertIn("[image:", proactive_msg.content)
            self.assertIn("[video:", proactive_msg.content)
            self.assertGreaterEqual(len(proactive_msg.buttons), 4)

            # 4. Odbiór nieprzeczytanych wiadomości (poll_incoming_messages)
            unread = duplex.poll_incoming_messages(unread_only=True, mark_as_read=True)
            self.assertEqual(len(unread), 1)
            self.assertEqual(unread[0].message_id, proactive_msg.message_id)
            self.assertEqual(unread[0].status, "READ")

            # 5. Przełączanie silników na klucze z .env i wysyłanie wiadomości Full-Duplex
            sel_gem = duplex.select_engine("gemini_ai_studio")
            self.assertEqual(sel_gem.engine_id, "gemini_ai_studio")
            self.assertIn("AIzaSyJYN-", sel_gem.masked_api_key)

            res_gem = duplex.send_duplex_message("Test silnika Gemini z .env")
            self.assertTrue(res_gem["ok"])
            self.assertEqual(res_gem["active_engine"]["engine_id"], "gemini_ai_studio")
            self.assertIn("[btn:", res_gem["reply"])
            self.assertIn("[chart:telemetry]", res_gem["reply"])

            # Powrót na domyślny silnik Ollama :11435
            sel_ship = duplex.select_engine("11435")
            self.assertEqual(sel_ship.engine_id, "ollama_ship_11435")

            # 6. Pętla tła Full-Duplex (Jyn wysyła wiadomość w tle)
            received_bg = []
            duplex.start_background_duplex_loop(
                interval_sec=0.05,
                max_emissions=1,
                callback=lambda m: received_bg.append(m),
            )
            time.sleep(0.2)
            duplex.stop_background_duplex_loop()
            self.assertEqual(len(received_bg), 1)
            self.assertEqual(received_bg[0].sender, "JYN_PROACTIVE")

            # 7. Integracja z JynChatEngine (/duplex, /proactive, /silniki)
            engine = JynChatEngine(config=self.cfg, ollama=SvlOllamaClient(self.cfg))
            t_engines = engine.send("/silniki")
            self.assertTrue(t_engines.ok)
            self.assertIn("ollama_ship_11435", t_engines.reply)
            self.assertIn("JYN_KEY_GEMINI_AI_STUDIO", t_engines.reply)

            t_proactive = engine.send("/proactive Meldunek z mostka SVL-364")
            self.assertTrue(t_proactive.ok)
            self.assertIn("PROAKTYWNA WIADOMOŚĆ OD JYN MITEK", t_proactive.reply)

            t_duplex = engine.send("/duplex status")
            self.assertTrue(t_duplex.ok)
            self.assertIn("FULL_DUPLEX_REALTIME_INTERACTIVE_NO_STREAM", t_duplex.reply)

    def test_omega_os_separate_cockpit_chat_and_multi_provider_vault(self):
        from JYN_OS.omega_multi_provider_vault import (
            OMEGA_16_AI_PROVIDERS_CATALOG,
            OMEGA_COCKPIT_HTML_PATH,
            OMEGA_REALTIME_CHAT_HTML_PATH,
            OmegaMultiProviderVault,
        )

        # 1. Weryfikacja osobnych plików GUI: Kokpit i Czat Real-Time
        self.assertTrue(OMEGA_COCKPIT_HTML_PATH.is_file())
        self.assertTrue(OMEGA_REALTIME_CHAT_HTML_PATH.is_file())

        cockpit_html = OMEGA_COCKPIT_HTML_PATH.read_text(encoding="utf-8")
        chat_html = OMEGA_REALTIME_CHAT_HTML_PATH.read_text(encoding="utf-8")

        self.assertIn("Omega_OS v8.0", cockpit_html)
        self.assertIn("Omega_OS_Realtime_Chat.html", cockpit_html)
        self.assertIn("SVL-364", cockpit_html)
        self.assertIn("ALLIANCE-CITADEL-PRIME", cockpit_html)
        self.assertIn("CUBE 364", cockpit_html)

        self.assertIn("Omega_OS v8.0", chat_html)
        self.assertIn("Omega_OS_Cockpit.html", chat_html)
        self.assertIn("Jyn Mitek", chat_html)
        self.assertIn("SI_Sphere", chat_html)
        self.assertIn("[██████████] 100%", chat_html)

        # 2. Weryfikacja Rejestru 16 Dostawców AI w SQLite i .env (credit_limit_usd = 100.0)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "omega_multi_provider_vault.sqlite3"
            vault = OmegaMultiProviderVault(config=self.cfg, db_path=db_path)

            self.assertEqual(len(OMEGA_16_AI_PROVIDERS_CATALOG), 16)
            providers = vault.list_providers()
            self.assertEqual(len(providers), 16)

            expected_env_vars = {
                "GEMINI_API_KEY",
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "XAI_API_KEY",
                "MISTRAL_API_KEY",
                "DEEPSEEK_API_KEY",
                "GROQ_API_KEY",
                "COHERE_API_KEY",
                "PERPLEXITY_API_KEY",
                "TOGETHER_API_KEY",
                "FIREWORKS_API_KEY",
                "HF_TOKEN",
                "OPENROUTER_API_KEY",
                "CLOUDFLARE_AI_KEY",
                "NVIDIA_NIM_API_KEY",
                "OLLAMA_SVL364_BRIDGE_KEY",
            }
            actual_env_vars = {p.env_var_name for p in providers}
            self.assertEqual(actual_env_vars, expected_env_vars)
            for p in providers:
                self.assertEqual(p.credit_limit_usd, 100.0)
                self.assertTrue(len(p.api_key) >= 16)

            # 3. Weryfikacja test_all_providers()
            diag = vault.test_all_providers()
            self.assertTrue(diag["ok"])
            self.assertEqual(diag["providers_count"], 16)
            self.assertEqual(diag["passed_count"], 16)
            self.assertEqual(diag["credit_limit_per_provider_usd"], 100.0)
            self.assertEqual(diag["total_configured_limit_usd"], 1600.0)
            self.assertEqual(diag["overall_progress_bar"], "[██████████] 100%")
            self.assertIn("[██████████] 100%", diag["report_pl"])

            # 4. Weryfikacja komend czatu (/omega, /kokpit, /czat, /dostawcy, /klucze)
            engine = JynChatEngine(config=self.cfg, ollama=SvlOllamaClient(self.cfg))
            for slash_cmd, expected_snippet in (
                ("/omega", "OMEGA_OS v8.0"),
                ("/kokpit", "Omega_OS_Cockpit.html"),
                ("/czat", "Omega_OS_Realtime_Chat.html"),
                ("/dostawcy", "ANTHROPIC_API_KEY"),
                ("/klucze", "NVIDIA_NIM_API_KEY"),
            ):
                turn = engine.send(slash_cmd)
                self.assertTrue(turn.ok)
                self.assertTrue(turn.local_command)
                self.assertIn(expected_snippet, turn.reply)

    def test_omega_continuous_self_healing_daemon(self):
        from JYN_OS.omega_continuous_daemon import OmegaContinuousDaemon

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            status_file = tmp_path / "omega_continuous_mission_status.json"
            log_file = tmp_path / "omega_continuous_daemon.log"

            daemon = OmegaContinuousDaemon(
                config=self.cfg,
                data_dir=tmp_path,
                status_path=status_file,
                log_path=log_file,
            )

            with patch.object(
                OmegaContinuousDaemon,
                "_probe_ollama_port",
                side_effect=lambda port, timeout=1.8: {
                    "port": port,
                    "url": f"http://127.0.0.1:{port}",
                    "online": True,
                    "version": "0.6.4-svl364-apex",
                    "latency_ms": 0.45,
                },
            ):
                cycle_res = daemon.run_cycle(auto_heal_ollama=False)

            self.assertTrue(cycle_res["ok"])
            self.assertGreaterEqual(cycle_res["cycle_count"], 1)
            self.assertEqual(cycle_res["progress_bar"], "[██████████] 100%")
            self.assertTrue(cycle_res["ollama_nodes"]["ok"])
            self.assertTrue(cycle_res["sqlite_integrity"]["ok"])
            self.assertEqual(cycle_res["sqlite_integrity"]["databases_verified"], 4)
            self.assertEqual(cycle_res["sqlite_integrity"]["google_hub_modules_count"], 40)
            self.assertEqual(cycle_res["providers_diagnostics"]["providers_count"], 16)
            self.assertEqual(cycle_res["providers_diagnostics"]["passed_count"], 16)
            self.assertTrue(status_file.is_file())
            self.assertTrue(log_file.is_file())

            report_pl = daemon.format_status_report_pl(cycle_res)
            self.assertIn("CONTINUOUS SELF-HEALING, TESTING & OPTIMIZATION DAEMON", report_pl)
            self.assertIn("[██████████] 100%", report_pl)

            engine = JynChatEngine(config=self.cfg, ollama=SvlOllamaClient(self.cfg))
            with patch.object(
                OmegaContinuousDaemon,
                "_probe_ollama_port",
                side_effect=lambda port, timeout=1.8: {
                    "port": port,
                    "url": f"http://127.0.0.1:{port}",
                    "online": True,
                    "version": "0.6.4-svl364-apex",
                    "latency_ms": 0.45,
                },
            ):
                d_turn = engine.send("/daemon status")
            self.assertTrue(d_turn.ok)
            self.assertTrue(d_turn.local_command)
            self.assertIn("CONTINUOUS SELF-HEALING", d_turn.reply)

    def test_ai_actively_uses_all_available_system_integrations(self):
        from JYN_OS.google_services_hub import GoogleServicesHub

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_omni_integrations.sqlite3"
            hub = GoogleServicesHub(config=self.cfg, ollama=SvlOllamaClient(self.cfg), db_path=db_path)
            engine = JynChatEngine(config=self.cfg, ollama=SvlOllamaClient(self.cfg), google_hub=hub)

            # 1. Zwykła tura rozmowy (engine.send) zawsze aktywuje wszystkie 5 głównych warstw integracji systemu
            mock_ollama_reply = {
                "model": "svl364-apex-uncensored:latest",
                "message": {
                    "content": "Melduję pełną gotowość wszystkich 5 warstw integracji pokładowych SVL-364 i Omega_OS v8.0."
                },
                "done": True,
                "eval_count": 18,
                "eval_duration": 300_000_000,
            }
            with patch(
                "JYN_OS.ollama_client.urllib.request.urlopen",
                return_value=io.BytesIO(json.dumps(mock_ollama_reply, ensure_ascii=False).encode("utf-8")),
            ):
                turn = engine.send("Cześć Jyn, zamelduj ogólny stan systemów")

            self.assertTrue(turn.ok)
            self.assertEqual(len(turn.ai_channels), 40)
            self.assertGreaterEqual(len(turn.invoked_modules), 5)
            invoked_service_ids = {m["service_id"] for m in turn.invoked_modules}
            expected_5_layers = {
                "ollama_dual_node_cluster_11435_11434",
                "omega_multi_provider_ai_vault_16",
                "google_services_hub_40_modules_orchestrator",
                "apex_citadel_alliance_and_space_fleet_pso",
                "omega_ring0_kernel_chroma_github_mcp_bridge",
            }
            self.assertTrue(expected_5_layers.issubset(invoked_service_ids))

            # 2. Dedykowana orkiestracja wszystkich integracji (/integracje, /omni, invoke_all_available_integrations)
            omni_turn = engine.send("/integracje")
            self.assertTrue(omni_turn.ok)
            self.assertTrue(omni_turn.local_command)
            self.assertEqual(omni_turn.endpoint, "universal_omni_integration_orchestrator")
            self.assertEqual(len(omni_turn.ai_channels), 40)
            self.assertGreaterEqual(len(omni_turn.invoked_modules), 5)
            self.assertIn("UNIVERSAL OMNI-INTEGRATION ORCHESTRATOR", omni_turn.reply)
            self.assertIn("[██████████] 100%", omni_turn.reply)
            self.assertIn("16/16 AKTYWNYCH", omni_turn.reply)
            self.assertIn("40/40 AKTYWNE", omni_turn.reply)


if __name__ == "__main__":
    unittest.main()







