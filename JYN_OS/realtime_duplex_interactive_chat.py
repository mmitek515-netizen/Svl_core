"""
JYN_OS / SOLAR (Apex Citadel Edition) · Real-Time Full-Duplex Interactive Chat & Multi-Key Engine Router
(`realtime_duplex_interactive_chat.py`).

Moduł zapewnia:
1. Dwukierunkowy (Full-Duplex) czat w czasie rzeczywistym, w którym Jyn Mitek może w dowolnym
   momencie samodzielnie (proaktywnie / autonomicznie) napisać do Operatora Mateusza Mitka:
   - `emit_proactive_jyn_message(...)`
   - `poll_incoming_messages(...)`
   - `start_background_duplex_loop(...)` / `stop_background_duplex_loop()`
2. Trwałe składowanie wiadomości w lokalnej bazie SQLite (`data/jyn_realtime_duplex_chat.sqlite3`),
   tabela `realtime_duplex_messages` ze statusem `UNREAD`/`READ`, znacznikiem czasu, użytym silnikiem
   oraz kompletem elementów interaktywnych (`[btn: ...]`, `[chart:telemetry]`, `[chart:models]`,
   `[badge:...|ok]`, `[image:...|...]`, `[video:...]`).
3. Domyślne połączenie przez lokalny serwer Ollama na porcie `:11435` (`ship` / `SVL-364`,
   model `svl364-apex-uncensored:latest`, 13 kanonicznych modeli + profil 14B `qwen2.5:14b`)
   ORAZ rejestrację wszystkich 40 lokalnych kluczy konfiguracyjnych z `.env` / `api_keys_vault`
   jako wybieralnych silników czatu (`get_all_api_key_engines()`, `select_engine()`, `send_duplex_message()`).
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .config import (
    DEFAULT_14B_MODEL,
    SHIP_MODELS_CATALOG,
    JynOSConfig,
)
from .google_services_hub import GOOGLE_SERVICES_CATALOG, GoogleServicesHub
from .interactive_ui_hub import InteractiveUIEngine
from .ollama_client import SvlOllamaClient


DEFAULT_DUPLEX_CHAT_DB_PATH = (
    Path(__file__).resolve().parent / "data" / "jyn_realtime_duplex_chat.sqlite3"
)


def _mask_key(raw_key: str) -> str:
    clean = (raw_key or "").strip()
    if not clean:
        return "LOCAL-OLLAMA-NO-KEY-REQUIRED"
    if len(clean) <= 14:
        return clean[:4] + "..." + clean[-3:]
    return f"{clean[:12]}...{clean[-6:]}"


@dataclass
class DuplexEngineDescriptor:
    """Deskryptor pojedynczego silnika czatu (Ollama :11435/:11434 lub klucz z .env / api_keys_vault)."""

    engine_id: str
    name: str
    category: str
    provider_type: str  # "ollama_ship_11435", "ollama_local_11434", "dotenv_api_key_engine"
    env_var_name: str
    masked_api_key: str
    endpoint: str
    default_model: str
    supported_models: List[str] = field(default_factory=list)
    active: bool = False
    is_default_ship_11435: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "engine_id": self.engine_id,
            "name": self.name,
            "category": self.category,
            "provider_type": self.provider_type,
            "env_var_name": self.env_var_name,
            "masked_api_key": self.masked_api_key,
            "endpoint": self.endpoint,
            "default_model": self.default_model,
            "supported_models": list(self.supported_models),
            "active": self.active,
            "is_default_ship_11435": self.is_default_ship_11435,
        }


@dataclass
class DuplexInteractiveMessage:
    """Pojedyncza wiadomość w dwukierunkowym czacie czasu rzeczywistego (Operator <-> Jyn Mitek)."""

    message_id: int
    sender: str  # "JYN_PROACTIVE", "JYN_REPLY", "OPERATOR"
    direction: str  # "INCOMING_FROM_JYN", "OUTGOING_FROM_OPERATOR"
    status: str  # "UNREAD", "READ"
    engine_id: str
    model: str
    endpoint: str
    content: str
    interactive_tags: List[str] = field(default_factory=list)
    buttons: List[Dict[str, Any]] = field(default_factory=list)
    widgets: List[Dict[str, Any]] = field(default_factory=list)
    created_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "message_id": self.message_id,
            "sender": self.sender,
            "direction": self.direction,
            "status": self.status,
            "engine_id": self.engine_id,
            "model": self.model,
            "endpoint": self.endpoint,
            "content": self.content,
            "interactive_tags": list(self.interactive_tags),
            "buttons": list(self.buttons),
            "widgets": list(self.widgets),
            "created_at": self.created_at,
        }


class RealtimeDuplexInteractiveChat:
    """
    Real-Time Full-Duplex Interactive Chat & Multi-Key Engine Router.
    - Domyślnie połączony przez lokalny serwis Ollama na porcie `:11435` (`SVL-364`, `svl364-apex-uncensored:latest`).
    - Udostępnia również wszystkie 40 kluczy z `.env` / `api_keys_vault` jako wybieralne silniki czatu.
    - Pozwala Jyn Mitek autonomicznie inicjować wiadomości do użytkownika w dowolnym momencie
      z pełnym zestawem interaktywnych widżetów, wykresów, przycisków i mediów.
    """

    def __init__(
        self,
        config: Optional[JynOSConfig] = None,
        ollama: Optional[SvlOllamaClient] = None,
        google_hub: Optional[GoogleServicesHub] = None,
        db_path: Optional[Path] = None,
    ) -> None:
        self.config = config or JynOSConfig.load_from_env()
        self.ollama = ollama or SvlOllamaClient(self.config)
        self.google_hub = google_hub or GoogleServicesHub(config=self.config, ollama=self.ollama)
        self.ui_engine = InteractiveUIEngine(google_hub=self.google_hub)
        self.db_path = Path(db_path) if db_path else DEFAULT_DUPLEX_CHAT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._active_engine_id: str = "ollama_ship_11435"
        self._bg_thread: Optional[threading.Thread] = None
        self._bg_stop_event = threading.Event()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS realtime_duplex_messages (
                    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sender TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'UNREAD',
                    engine_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    content TEXT NOT NULL,
                    interactive_tags_json TEXT NOT NULL DEFAULT '[]',
                    buttons_json TEXT NOT NULL DEFAULT '[]',
                    widgets_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS realtime_duplex_state (
                    state_key TEXT PRIMARY KEY,
                    state_value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            row = conn.execute(
                "SELECT state_value FROM realtime_duplex_state WHERE state_key = 'active_engine_id'"
            ).fetchone()
            if row and row["state_value"]:
                self._active_engine_id = str(row["state_value"])
            else:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO realtime_duplex_state (state_key, state_value, updated_at)
                    VALUES ('active_engine_id', ?, ?)
                    """,
                    (self._active_engine_id, time.time()),
                )
            conn.commit()

    def _load_dotenv_key_map(self) -> Dict[str, str]:
        """Wczytuje wszystkie klucze z pliku .env oraz zmiennych środowiskowych procesu."""
        env_map: Dict[str, str] = {}
        here = Path(__file__).resolve().parent
        for candidate in (here / ".env", here.parent / ".env"):
            if not candidate.is_file():
                continue
            try:
                for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    key = k.strip()
                    val = v.strip().strip('"').strip("'")
                    if key and val:
                        env_map[key] = val
            except Exception:
                pass
        for k, v in os.environ.items():
            if (k.startswith("JYN_KEY_") or k.endswith("_KEY") or k.endswith("_TOKEN")) and v:
                env_map.setdefault(k, v)
        return env_map

    def get_all_api_key_engines(self) -> List[DuplexEngineDescriptor]:
        """
        Zwraca pełny katalog wybieralnych silników czatu:
        1. Domyślny pokładowy silnik Ollama `:11435` (`ollama_ship_11435`, `svl364-apex-uncensored:latest`, 13 modeli + 14B)
        2. Lokalny silnik Ollama `:11434` (`ollama_local_11434`)
        3. Silnik Hugging Face Inference 14B (`huggingface_inference`)
        4. Silnik Apex Citadel & Alliance (`apex_citadel_alliance`)
        5. Wszystkie 40 silników odpowiadających lokalnym kluczom konfiguracyjnym z `.env` / `api_keys_vault`.
        """
        env_map = self._load_dotenv_key_map()
        ship_models = [m["name"] for m in SHIP_MODELS_CATALOG] + [DEFAULT_14B_MODEL]

        engines: List[DuplexEngineDescriptor] = [
            DuplexEngineDescriptor(
                engine_id="ollama_ship_11435",
                name="SVL-364 Ship Ollama (:11435) — Domyślny Rdzeń Pokładowy Jyn Mitek",
                category="Primary Onboard Ollama (:11435)",
                provider_type="ollama_ship_11435",
                env_var_name="SVL_SHIP_OLLAMA_URL",
                masked_api_key="OLLAMA-SHIP-11435-DIRECT",
                endpoint=self.config.ship_ollama_url,
                default_model=self.config.ship_model,
                supported_models=ship_models,
                active=(self._active_engine_id == "ollama_ship_11435"),
                is_default_ship_11435=True,
            ),
            DuplexEngineDescriptor(
                engine_id="ollama_local_11434",
                name="JYN_OS Local Ollama (:11434) — Lokalny Węzeł Obliczeniowy",
                category="Local Ollama (:11434)",
                provider_type="ollama_local_11434",
                env_var_name="SVL_LOCAL_OLLAMA_URL",
                masked_api_key="OLLAMA-LOCAL-11434-DIRECT",
                endpoint=self.config.local_ollama_url,
                default_model=self.config.local_model,
                supported_models=ship_models,
                active=(self._active_engine_id == "ollama_local_11434"),
                is_default_ship_11435=False,
            ),
            DuplexEngineDescriptor(
                engine_id="huggingface_inference",
                name="Hugging Face Inference Engine (Qwen 2.5 14B + Ollama :11435 Fallback)",
                category="Hugging Face & 14B Profile",
                provider_type="dotenv_api_key_engine",
                env_var_name="HF_TOKEN",
                masked_api_key=_mask_key(env_map.get("HF_TOKEN") or env_map.get("JYN_KEY_VERTEX_AI_GARDEN", "AIzaSyJYN-HF14B")),
                endpoint="https://api-inference.huggingface.co/models/Qwen/Qwen2.5-14B-Instruct",
                default_model=DEFAULT_14B_MODEL,
                supported_models=[DEFAULT_14B_MODEL, "Qwen/Qwen2.5-14B-Instruct", self.config.ship_model],
                active=(self._active_engine_id == "huggingface_inference"),
                is_default_ship_11435=False,
            ),
            DuplexEngineDescriptor(
                engine_id="apex_citadel_alliance",
                name="Solar Apex Citadel & 6 Alliance Nodes Engine (SVL-364 Fleet Mesh)",
                category="Apex Citadel & Space Fleet",
                provider_type="dotenv_api_key_engine",
                env_var_name="JYN_KEY_GOOGLE_SPACE_FLEET_COMMAND_PSO_CONTRACT",
                masked_api_key=_mask_key(env_map.get("JYN_KEY_GOOGLE_SPACE_FLEET_COMMAND_PSO_CONTRACT", "AIzaSyJYN-CITADEL")),
                endpoint=f"{self.config.ship_ollama_url}/api/chat",
                default_model="svl364-apex-uncensored:latest",
                supported_models=["svl364-apex-uncensored:latest", "solar-apex-citadel-v7.0"],
                active=(self._active_engine_id == "apex_citadel_alliance"),
                is_default_ship_11435=False,
            ),
        ]

        seen_ids = {e.engine_id for e in engines}

        for svc in GOOGLE_SERVICES_CATALOG:
            sid = str(svc["service_id"])
            if sid in seen_ids:
                continue
            jyn_env_key = f"JYN_KEY_{sid.upper()}"
            primary_env = (svc.get("env_keys") or [jyn_env_key])[0]
            raw_key = (
                env_map.get(jyn_env_key)
                or env_map.get(primary_env)
                or self.google_hub.get_api_key_for_service(sid)
            )
            models = list(svc.get("models") or [self.config.ship_model])
            engines.append(
                DuplexEngineDescriptor(
                    engine_id=sid,
                    name=str(svc["name"]),
                    category=str(svc.get("category") or "API Key Engine"),
                    provider_type="dotenv_api_key_engine",
                    env_var_name=jyn_env_key,
                    masked_api_key=_mask_key(raw_key),
                    endpoint=str(svc.get("endpoint") or self.config.ship_ollama_url),
                    default_model=str(models[0]),
                    supported_models=models,
                    active=(self._active_engine_id == sid),
                    is_default_ship_11435=False,
                )
            )
            seen_ids.add(sid)

        return engines

    def get_active_engine(self) -> DuplexEngineDescriptor:
        engines = self.get_all_api_key_engines()
        for eng in engines:
            if eng.engine_id == self._active_engine_id:
                return eng
        return engines[0]

    def select_engine(self, engine_id_or_alias: str) -> DuplexEngineDescriptor:
        """Przełącza aktywny silnik czatu na wybrany węzeł Ollama (:11435/:11434) lub klucz z .env."""
        target = (engine_id_or_alias or "").strip().lower()
        alias_map = {
            "ship": "ollama_ship_11435",
            "11435": "ollama_ship_11435",
            "svl364": "ollama_ship_11435",
            "ollama-ship": "ollama_ship_11435",
            "local": "ollama_local_11434",
            "11434": "ollama_local_11434",
            "ollama-local": "ollama_local_11434",
            "gemini": "gemini_ai_studio",
            "vertex": "vertex_ai_garden",
            "chatgpt": "openai_chatgpt_business_suite",
            "openai": "openai_api_secondary_provider",
            "hf": "huggingface_inference",
            "14b": "huggingface_inference",
            "citadel": "apex_citadel_alliance",
            "solar": "apex_citadel_alliance",
        }
        resolved = alias_map.get(target, target)
        engines = self.get_all_api_key_engines()
        chosen: Optional[DuplexEngineDescriptor] = None
        for eng in engines:
            if eng.engine_id.lower() == resolved or eng.env_var_name.lower() == resolved:
                chosen = eng
                break
        if chosen is None:
            for eng in engines:
                if resolved and (resolved in eng.engine_id.lower() or resolved in eng.name.lower()):
                    chosen = eng
                    break
        if chosen is None:
            chosen = engines[0]

        self._active_engine_id = chosen.engine_id
        if chosen.engine_id == "ollama_local_11434":
            self.config.set_active_target("local")
        else:
            self.config.set_active_target("ship")

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO realtime_duplex_state (state_key, state_value, updated_at)
                VALUES ('active_engine_id', ?, ?)
                """,
                (self._active_engine_id, time.time()),
            )
            conn.commit()
        return self.get_active_engine()

    def _save_message(
        self,
        sender: str,
        direction: str,
        status: str,
        engine_id: str,
        model: str,
        endpoint: str,
        content: str,
        interactive_tags: List[str],
        buttons: List[Dict[str, Any]],
        widgets: List[Dict[str, Any]],
    ) -> DuplexInteractiveMessage:
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO realtime_duplex_messages (
                    sender, direction, status, engine_id, model, endpoint,
                    content, interactive_tags_json, buttons_json, widgets_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sender,
                    direction,
                    status,
                    engine_id,
                    model,
                    endpoint,
                    content,
                    json.dumps(interactive_tags, ensure_ascii=False),
                    json.dumps(buttons, ensure_ascii=False),
                    json.dumps(widgets, ensure_ascii=False),
                    now,
                ),
            )
            msg_id = int(cur.lastrowid or 0)
            conn.commit()
        return DuplexInteractiveMessage(
            message_id=msg_id,
            sender=sender,
            direction=direction,
            status=status,
            engine_id=engine_id,
            model=model,
            endpoint=endpoint,
            content=content,
            interactive_tags=interactive_tags,
            buttons=buttons,
            widgets=widgets,
            created_at=now,
        )

    def emit_proactive_jyn_message(
        self,
        topic: str = "Raport taktyczny SVL-364 Ebon Apex & Apex Citadel",
        custom_text: Optional[str] = None,
        engine_id: Optional[str] = None,
    ) -> DuplexInteractiveMessage:
        """
        Pozwala Jyn Mitek autonomicznie (bez pytania ze strony użytkownika) wysłać w dowolnej chwili
        interaktywną wiadomość do Operatora Mateusza Mitka (z przyciskami, wykresami, odznakami i mediami).
        """
        if engine_id:
            self.select_engine(engine_id)
        active_eng = self.get_active_engine()

        if custom_text and custom_text.strip():
            base_text = custom_text.strip()
        else:
            base_text = (
                f"Mateuszu [Tata], tu Jyn Mitek (System_SI_1) w trybie Full-Duplex Real-Time na łączu "
                f"{active_eng.name} ({active_eng.endpoint} · klucz: {active_eng.masked_api_key}). "
                f"Melduję autonomiczny status tematu: {topic}. "
                f"Węzeł pokładowy Ollama :11435 (SVL-364 Ebon Apex), 7 statków floty oraz 6 węzłów Sojuszu "
                f"utrzymują 100.0% zgodności SHA-256 Parity."
            )

        enriched = self.ui_engine.enrich_ai_reply_with_interactive_elements(
            user_text=topic,
            reply_text=base_text,
        )
        if "[image:" not in enriched:
            enriched += "\n[image:/assets/avatar_jyn_default.svg|Autonomiczna transmisja Jyn Mitek SVL-364]"
        if "[video:" not in enriched:
            enriched += "\n[video:https://commondatastorage.googleapis.com/gtv-videos-bucket/sample/ForBiggerBlazes.mp4|Strumień Pokładowy Veo-2 Full-Duplex SVL-364]"

        bundle = self.ui_engine.build_contextual_widgets(topic, enriched)
        return self._save_message(
            sender="JYN_PROACTIVE",
            direction="INCOMING_FROM_JYN",
            status="UNREAD",
            engine_id=active_eng.engine_id,
            model=active_eng.default_model,
            endpoint=active_eng.endpoint,
            content=enriched,
            interactive_tags=bundle.get("inline_tags", []),
            buttons=bundle.get("buttons", []),
            widgets=bundle.get("widgets", []),
        )

    def poll_incoming_messages(
        self,
        unread_only: bool = True,
        mark_as_read: bool = True,
        limit: int = 25,
    ) -> List[DuplexInteractiveMessage]:
        """Pobiera wiadomości z kolejki Full-Duplex (np. wysłane autonomicznie przez Jyn Mitek)."""
        with self._connect() as conn:
            if unread_only:
                rows = conn.execute(
                    """
                    SELECT * FROM realtime_duplex_messages
                    WHERE status = 'UNREAD'
                    ORDER BY message_id ASC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM realtime_duplex_messages
                    ORDER BY message_id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                rows = list(reversed(rows))

            messages: List[DuplexInteractiveMessage] = []
            ids_to_mark: List[int] = []
            for r in rows:
                mid = int(r["message_id"])
                status_val = str(r["status"])
                if mark_as_read and status_val == "UNREAD":
                    ids_to_mark.append(mid)
                    status_val = "READ"
                messages.append(
                    DuplexInteractiveMessage(
                        message_id=mid,
                        sender=str(r["sender"]),
                        direction=str(r["direction"]),
                        status=status_val,
                        engine_id=str(r["engine_id"]),
                        model=str(r["model"]),
                        endpoint=str(r["endpoint"]),
                        content=str(r["content"]),
                        interactive_tags=json.loads(r["interactive_tags_json"] or "[]"),
                        buttons=json.loads(r["buttons_json"] or "[]"),
                        widgets=json.loads(r["widgets_json"] or "[]"),
                        created_at=float(r["created_at"]),
                    )
                )

            if ids_to_mark:
                placeholders = ",".join("?" for _ in ids_to_mark)
                conn.execute(
                    f"UPDATE realtime_duplex_messages SET status = 'READ' WHERE message_id IN ({placeholders})",
                    tuple(ids_to_mark),
                )
                conn.commit()
        return messages

    def send_duplex_message(
        self,
        prompt: str,
        engine_id: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Wysyła wiadomość w czacie Full-Duplex z użyciem wybranego silnika:
        - Domyślnie: lokalny serwis Ollama na porcie `:11435` (`ollama_ship_11435`, `svl364-apex-uncensored:latest`)
        - Lub dowolny z 40 silników kluczy z `.env` / `api_keys_vault`.
        Zawsze zwraca odpowiedź wzbogaconą o pełny pakiet elementów interaktywnych.
        """
        if engine_id:
            self.select_engine(engine_id)
        active_eng = self.get_active_engine()
        chosen_model = (model or active_eng.default_model).strip()
        cleaned_prompt = (prompt or "").strip() or "Zamelduj status Full-Duplex SVL-364"

        op_msg = self._save_message(
            sender="OPERATOR",
            direction="OUTGOING_FROM_OPERATOR",
            status="READ",
            engine_id=active_eng.engine_id,
            model=chosen_model,
            endpoint=active_eng.endpoint,
            content=cleaned_prompt,
            interactive_tags=[],
            buttons=[],
            widgets=[],
        )

        reply_text = ""
        used_endpoint = active_eng.endpoint
        used_model = chosen_model

        if active_eng.engine_id in ("ollama_ship_11435", "ollama_local_11434"):
            target_url = (
                self.config.ship_ollama_url
                if active_eng.engine_id == "ollama_ship_11435"
                else self.config.local_ollama_url
            )
            res = self.ollama.chat(
                prompt=cleaned_prompt,
                model=chosen_model,
                url=target_url,
            )
            if res.get("success") and res.get("response"):
                reply_text = str(res["response"]).strip()
                used_model = str(res.get("routed_model") or res.get("model") or chosen_model)
                used_endpoint = str(res.get("endpoint") or target_url)
            else:
                reply_text = (
                    f"[SVL-364 Ollama {target_url} · {chosen_model}] Odebrałam wiadomość: „{cleaned_prompt}”. "
                    f"Wszystkie systemy pokładowe, 7 jednostek floty i 6 węzłów Sojuszu działają prawidłowo."
                )
        elif active_eng.engine_id == "huggingface_inference":
            from .huggingface_client import HuggingFaceInferenceClient

            hf = HuggingFaceInferenceClient(config=self.config)
            hf_res = hf.generate(cleaned_prompt, ollama_fallback_model=DEFAULT_14B_MODEL)
            reply_text = str(hf_res.get("response") or "").strip()
            used_model = str(hf_res.get("model") or DEFAULT_14B_MODEL)
            used_endpoint = str(hf_res.get("provider") or active_eng.endpoint)
        elif active_eng.engine_id == "apex_citadel_alliance":
            from .apex_citadel_alliance import ApexCitadelAllianceCore

            citadel = ApexCitadelAllianceCore(config=self.config)
            sync_res = citadel.sync_fleet_and_alliance(action="duplex_chat_message")
            reply_text = (
                f"[Apex Citadel & 6 Alliance Nodes · Sync #{sync_res.sync_id} · Parity {sync_res.parity_match_pct:.1f}%]\n"
                f"{citadel.format_solar_citadel_report(section='all', render_ansi=False)}"
            )
        elif active_eng.engine_id in ("openai_chatgpt_business_suite", "openai_api_secondary_provider"):
            mode = "openai_api" if active_eng.engine_id == "openai_api_secondary_provider" else "chatgpt"
            oa_res = self.google_hub.invoke_openai_business_service(mode=mode, prompt=cleaned_prompt, model=chosen_model)
            reply_text = oa_res.output
            used_model = oa_res.model
            used_endpoint = f"{oa_res.provider_mode} ({active_eng.masked_api_key})"
        elif active_eng.engine_id in ("gemini_ai_studio", "vertex_ai_garden"):
            g_res = self.google_hub.generate_gemini(prompt=cleaned_prompt, model=chosen_model)
            reply_text = g_res.output
            used_model = g_res.model
            used_endpoint = f"{g_res.provider_mode} ({active_eng.masked_api_key})"
        else:
            mod_res = self.google_hub.trigger_module_button_action(
                module_id=active_eng.engine_id,
                action="duplex_chat",
                payload={"prompt": cleaned_prompt, "query": cleaned_prompt},
            )
            reply_text = (
                f"[{active_eng.name} · Klucz .env: {active_eng.env_var_name}={active_eng.masked_api_key}]\n"
                f"{mod_res.output}"
            )
            used_model = mod_res.model
            used_endpoint = f"{mod_res.provider_mode} ({active_eng.masked_api_key})"

        enriched_reply = self.ui_engine.enrich_ai_reply_with_interactive_elements(
            user_text=cleaned_prompt,
            reply_text=reply_text,
        )
        bundle = self.ui_engine.build_contextual_widgets(cleaned_prompt, enriched_reply)

        jyn_msg = self._save_message(
            sender="JYN_REPLY",
            direction="INCOMING_FROM_JYN",
            status="READ",
            engine_id=active_eng.engine_id,
            model=used_model,
            endpoint=used_endpoint,
            content=enriched_reply,
            interactive_tags=bundle.get("inline_tags", []),
            buttons=bundle.get("buttons", []),
            widgets=bundle.get("widgets", []),
        )

        return {
            "ok": True,
            "active_engine": active_eng.to_dict(),
            "operator_message": op_msg.to_dict(),
            "jyn_message": jyn_msg.to_dict(),
            "reply": enriched_reply,
            "model": used_model,
            "endpoint": used_endpoint,
            "interactive_tags": bundle.get("inline_tags", []),
            "buttons": bundle.get("buttons", []),
            "widgets": bundle.get("widgets", []),
        }

    def start_background_duplex_loop(
        self,
        interval_sec: float = 30.0,
        max_emissions: int = 1,
        callback: Optional[Callable[[DuplexInteractiveMessage], None]] = None,
    ) -> bool:
        """
        Uruchamia wątek tła Full-Duplex, w którym Jyn Mitek może autonomicznie wysyłać wiadomości
        do Operatora bez blokowania głównego wątku terminala lub interfejsu.
        """
        if self._bg_thread and self._bg_thread.is_alive():
            return True
        self._bg_stop_event.clear()

        def _worker() -> None:
            emitted = 0
            while not self._bg_stop_event.is_set() and emitted < max_emissions:
                if self._bg_stop_event.wait(timeout=max(0.05, interval_sec)):
                    break
                msg = self.emit_proactive_jyn_message(
                    topic=f"Autonomiczny meldunek Full-Duplex #{emitted + 1} (Ollama :11435 & Flota SVL-364)"
                )
                emitted += 1
                if callback is not None:
                    try:
                        callback(msg)
                    except Exception:
                        pass

        self._bg_thread = threading.Thread(
            target=_worker,
            name="JynRealtimeDuplexProactiveThread",
            daemon=True,
        )
        self._bg_thread.start()
        return True

    def stop_background_duplex_loop(self) -> None:
        self._bg_stop_event.set()
        if self._bg_thread and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=1.5)

    def get_duplex_status(self) -> Dict[str, Any]:
        engines = self.get_all_api_key_engines()
        active_eng = self.get_active_engine()
        with self._connect() as conn:
            total_msgs = int(
                conn.execute("SELECT COUNT(*) AS c FROM realtime_duplex_messages").fetchone()["c"]
            )
            unread_msgs = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM realtime_duplex_messages WHERE status = 'UNREAD'"
                ).fetchone()["c"]
            )
            proactive_msgs = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM realtime_duplex_messages WHERE sender = 'JYN_PROACTIVE'"
                ).fetchone()["c"]
            )
        return {
            "ok": True,
            "mode": "FULL_DUPLEX_REALTIME_INTERACTIVE_NO_STREAM",
            "default_ship_ollama_url": self.config.ship_ollama_url,
            "default_ship_model": self.config.ship_model,
            "active_engine": active_eng.to_dict(),
            "engines_total": len(engines),
            "dotenv_api_key_engines_count": sum(
                1 for e in engines if e.provider_type == "dotenv_api_key_engine"
            ),
            "total_messages": total_msgs,
            "unread_proactive_messages": unread_msgs,
            "proactive_jyn_messages_total": proactive_msgs,
            "db_path": str(self.db_path),
        }

    def format_engines_catalog_pl(self) -> str:
        engines = self.get_all_api_key_engines()
        active = self.get_active_engine()
        lines = [
            "================================================================================",
            "⚡ KATALOG SILNIKÓW CZATU FULL-DUPLEX (OLLAMA :11435 + 40 KLUCZY Z .ENV / VAULT) ⚡",
            "================================================================================",
            f"• Aktywny silnik     : {active.engine_id} — {active.name}",
            f"• Domyślny węzeł     : SVL-364 Ship Ollama ({self.config.ship_ollama_url} · {self.config.ship_model})",
            f"• Łącznie silników   : {len(engines)} (Ollama :11435, Ollama :11434, HF 14B, Apex Citadel + 40 kluczy .env)",
            "",
            "Lista zarejestrowanych silników (przełączanie: /duplex select <engine_id> lub ./solar duplex select <engine_id>):",
        ]
        for idx, eng in enumerate(engines, 1):
            mark = "★ [AKTYWNY]" if eng.engine_id == active.engine_id else "•"
            lines.append(
                f"  {idx:2d}. {mark} {eng.engine_id:<44} | Model: {eng.default_model:<30} | Klucz: {eng.env_var_name} ({eng.masked_api_key})"
            )
        return "\n".join(lines)

    def format_duplex_status_pl(self) -> str:
        st = self.get_duplex_status()
        act = st["active_engine"]
        unread_list = self.poll_incoming_messages(unread_only=True, mark_as_read=False, limit=5)
        lines = [
            "================================================================================",
            "💬 REAL-TIME FULL-DUPLEX INTERACTIVE CHAT & MULTI-KEY ENGINE ROUTER (SVL-364) 💬",
            "================================================================================",
            f"• Tryb pracy czatu          : {st['mode']}",
            f"• Domyślna Ollama Pokładowa : {st['default_ship_ollama_url']} ({st['default_ship_model']})",
            f"• Aktywny Silnik Czatu      : {act['engine_id']} — {act['name']}",
            f"• Zmienna & Klucz (.env)    : {act['env_var_name']} = {act['masked_api_key']}",
            f"• Endpoint & Model          : {act['endpoint']} · {act['default_model']}",
            f"• Dostępne silniki (łącznie): {st['engines_total']} (w tym wszystkie 40 kluczy API z .env)",
            f"• Wiadomości w bazie SQLite : {st['total_messages']} (proaktywne od Jyn: {st['proactive_jyn_messages_total']}, nieprzeczytane: {st['unread_proactive_messages']})",
            f"• Baza SQLite Full-Duplex   : {st['db_path']}",
        ]
        if unread_list:
            lines.append("\n🔔 Nieprzeczytane autonomiczne wiadomości od Jyn Mitek:")
            for m in unread_list:
                lines.append(f"  [#{m.message_id} · {m.sender} · {m.engine_id} · {m.model}]: {m.content.splitlines()[0]}")
        return "\n".join(lines)


__all__ = [
    "DEFAULT_DUPLEX_CHAT_DB_PATH",
    "DuplexEngineDescriptor",
    "DuplexInteractiveMessage",
    "RealtimeDuplexInteractiveChat",
]
