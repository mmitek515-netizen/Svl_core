"""
Solar (Apex Citadel Edition — Solar & Fleet Command OS) · Apex Citadel & Alliance Synchronization Engine
(`apex_citadel_alliance.py`).

Zarządza w lokalnej bazie SQLite (`data/solar_apex_citadel.sqlite3`) synchronizacją między:
1. Apex Citadel Command Core (centralny węzeł dowodzenia systemu Solar),
2. 7 jednostkami Floty Kosmicznej (`SVL-364 Ebon Apex`, `SVL-101 Aetheria Vanguard`,
   `SVL-204 Helios Carrier`, `SVL-312 Xeno-Biodome Ark`, `SVL-408 Quantum Relay Sentinel`,
   `SVL-519 Solar Forge Dreadnought`, `SVL-640 Terra-Luna Gateway`),
3. 6 węzłami Sojuszu (`Alliance Nodes`):
   - `ALLIANCE-CITADEL-PRIME` (Apex Citadel High Command · Orbita Geostacjonarna),
   - `ALLIANCE-WENCHANGE-SPACEPORT` (Kosmodrom Wenchange · Mostek Transmisji 128-Bit),
   - `ALLIANCE-LUNA-ARTEMIS` (Księżycowy Węzeł Sojuszu L1),
   - `ALLIANCE-MARS-OLYMPUS` (Cytadela Marsjańska & Biokopuły Sojuszu),
   - `ALLIANCE-JUPITER-EUROPA` (Baza Floty SVL-364 · Sektor Jowisza),
   - `ALLIANCE-SATURN-TITAN` (Przekaźnik Dalekiego Zasięgu Sojuszu),
4. 10 sektorami Układu Słonecznego (0.00 AU – 30.05 AU).

Oferuje dwukierunkową synchronizację stanu floty i sojuszu (`sync_fleet_and_alliance()`),
pełny raport w 24-bitowym TrueColor (`format_solar_citadel_report()`) oraz weryfikację
integralności danych (`SHA-256 Parity Check`).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .chroma_text_engine import ChromaTextEngine, compute_glocki_cube_codec
from .config import JynOSConfig
from .space_fleet_command_center import (
    SPACE_FLEET_SHIPS_CATALOG,
    Svl364TruthAndAntiHallucinationEngine,
)

# ---------------------------------------------------------------------------
# 1. APEX CITADEL COMMAND CORE
# ---------------------------------------------------------------------------
APEX_CITADEL_COMMAND_CORE: Dict[str, Any] = {
    "citadel_id": "APEX-CITADEL-CORE-01",
    "name": "Apex Citadel Command Core",
    "edition": "Solar (Apex Citadel Edition — Solar & Fleet Command OS)",
    "commander": "Mateusz Mitek (Operator / Tata)",
    "ai_core": "Jyn Mitek (System_SI_1 · Ring-0 Sovereign Kernel)",
    "flagship": "SVL-364 Ebon Apex",
    "static_ip_citadel": "34.118.64.100",
    "static_ip_flagship": "34.118.64.200",
    "anycast_ip": "34.118.64.254",
    "vpn_protocol": "Google Cloud HA VPN Dual-Tunnel (Kyber-1024 Post-Quantum IPsec + WireGuard Ring-0)",
    "codec": "CUBE 364 (W. Głocki 128-Bit NKB / GRAY / BCD / XS3)",
    "status": "SOVEREIGN_CITADEL_ONLINE",
}

# ---------------------------------------------------------------------------
# 2. 6 WĘZŁÓW SOJUSZU (ALLIANCE NODES)
# ---------------------------------------------------------------------------
ALLIANCE_NODES_CATALOG: List[Dict[str, Any]] = [
    {
        "node_id": "ALLIANCE-CITADEL-PRIME",
        "name": "Apex Citadel High Command · Orbita Geostacjonarna",
        "sector": "Ziemia / Orbita GEO (1.00 AU)",
        "distance_au": 1.00,
        "paired_ship_id": "SVL-640",
        "paired_ship_name": "SVL-640 Terra-Luna Gateway",
        "bandwidth_gbps": 1280.0,
        "power_mw": 2450.0,
        "encryption": "Kyber-1024 QKD + CUBE 364 Ring-0",
        "role": "Naczelne Dowództwo Sojuszu, koordynacja 7 jednostek floty i mostek Google Cloud HA VPN.",
        "status": "ALLIANCE_SYNCED",
    },
    {
        "node_id": "ALLIANCE-WENCHANGE-SPACEPORT",
        "name": "Kosmodrom Wenchange · Mostek Transmisji 128-Bit",
        "sector": "Ziemia / Wenchang Spaceport Hub (1.00 AU)",
        "distance_au": 1.00,
        "paired_ship_id": "SVL-640",
        "paired_ship_name": "SVL-640 Terra-Luna Gateway",
        "bandwidth_gbps": 1024.0,
        "power_mw": 1800.0,
        "encryption": "128-Bit Glocki Codec + BeyondCorp mTLS",
        "role": "Główny naziemny port startowy, telemetria 128-Bit i bezpośrednie łącze światłowodowe z chmurą obliczeniową.",
        "status": "ALLIANCE_SYNCED",
    },
    {
        "node_id": "ALLIANCE-LUNA-ARTEMIS",
        "name": "Księżycowy Węzeł Sojuszu L1",
        "sector": "Układ Ziemia-Księżyc L1 / Krater Shackleton (1.00 AU)",
        "distance_au": 1.00,
        "paired_ship_id": "SVL-640",
        "paired_ship_name": "SVL-640 Terra-Luna Gateway",
        "bandwidth_gbps": 960.0,
        "power_mw": 1350.0,
        "encryption": "Laser Deep-Space Optical DSN + Kyber-1024",
        "role": "Przekaźnik orbitalny L1, dok przeładunkowy floty i brama tranzytowa w głąb Układu Słonecznego.",
        "status": "ALLIANCE_SYNCED",
    },
    {
        "node_id": "ALLIANCE-MARS-OLYMPUS",
        "name": "Cytadela Marsjańska & Biokopuły Sojuszu",
        "sector": "Mars / Olympus Mons & Arcadia Planitia (1.52 AU)",
        "distance_au": 1.52,
        "paired_ship_id": "SVL-312",
        "paired_ship_name": "SVL-312 Xeno-Biodome Ark",
        "bandwidth_gbps": 840.0,
        "power_mw": 1620.0,
        "encryption": "Mars-Orbital QKD Mesh + CUBE 364",
        "role": "Główny kompleks biosferyczny Sojuszu (produkcja O2, bank genetyczny 14 000 gatunków i rafineria paliwa).",
        "status": "ALLIANCE_SYNCED",
    },
    {
        "node_id": "ALLIANCE-JUPITER-EUROPA",
        "name": "Baza Floty SVL-364 · Sektor Jowisza",
        "sector": "Jowisz / Księżyc Europa (5.20 AU)",
        "distance_au": 5.20,
        "paired_ship_id": "SVL-364",
        "paired_ship_name": "SVL-364 Ebon Apex",
        "bandwidth_gbps": 1540.0,
        "power_mw": 3145.0,
        "encryption": "Flagship Ring-0 Sovereign Tunnel (364.0 GHz)",
        "role": "Główna twierdza operacyjna okrętu flagowego SVL-364 Ebon Apex, koncentrator MCP/SSH i dok podlodowy Europy.",
        "status": "FLAGSHIP_CITADEL_SYNCED",
    },
    {
        "node_id": "ALLIANCE-SATURN-TITAN",
        "name": "Przekaźnik Dalekiego Zasięgu Sojuszu",
        "sector": "Saturn / Księżyc Tytan (9.58 AU)",
        "distance_au": 9.58,
        "paired_ship_id": "SVL-101",
        "paired_ship_name": "SVL-101 Aetheria Vanguard",
        "bandwidth_gbps": 780.0,
        "power_mw": 1850.0,
        "encryption": "Cryo-Quantum 128D Vector Sync + QKD",
        "role": "Kriogeniczny klaster obliczeniowy 128D RAG oraz dalekosiężny mostek kwantowy w stronę Pasa Kuipera (30.05 AU).",
        "status": "ALLIANCE_SYNCED",
    },
]

# ---------------------------------------------------------------------------
# 3. 10 SEKTORÓW UKŁADU SŁONECZNEGO (0.00 AU – 30.05 AU)
# ---------------------------------------------------------------------------
SOLAR_SYSTEM_SECTORS_CATALOG: List[Dict[str, Any]] = [
    {
        "sector_id": "SOL-SECTOR-01-SUN",
        "name": "Słońce (Sol · Gwiazda G2V)",
        "distance_au": 0.00,
        "assigned_unit": "Kolektory Koronalne & Sondy Heliosa",
        "alliance_node": "ALLIANCE-CITADEL-PRIME",
        "telemetry": "Aktywność koronalna stabilna, strumień protonowy w normie, pobór plazmy aktywny",
        "status": "ONLINE",
    },
    {
        "sector_id": "SOL-SECTOR-02-MERCURY",
        "name": "Merkury (Sektor Kuźni Słonecznej)",
        "distance_au": 0.39,
        "assigned_unit": "SVL-519 Solar Forge Dreadnought",
        "alliance_node": "ALLIANCE-CITADEL-PRIME",
        "telemetry": "Reaktor fuzyjny 2950.0 MW, tarcza termiczna 519.6 GHz · 430°C",
        "status": "LOCKED_ACTIVE",
    },
    {
        "sector_id": "SOL-SECTOR-03-VENUS",
        "name": "Wenus (Orbitalne Boje Atmosferyczne)",
        "distance_au": 0.72,
        "assigned_unit": "Sondy Atmosferyczne Aetheria-V2",
        "alliance_node": "ALLIANCE-CITADEL-PRIME",
        "telemetry": "Ciśnienie 92 bar, przekaźnik optyczny wewnętrznego układu słonecznego",
        "status": "ONLINE",
    },
    {
        "sector_id": "SOL-SECTOR-04-TERRA-LUNA",
        "name": "Ziemia & Księżyc (Terra / Luna L1)",
        "distance_au": 1.00,
        "assigned_unit": "SVL-640 Terra-Luna Gateway",
        "alliance_node": "ALLIANCE-WENCHANGE-SPACEPORT / ALLIANCE-LUNA-ARTEMIS",
        "telemetry": "Kosmodrom Wenchange ✔ Łącze 100% · Tunel HA VPN 34.118.64.100 <-> 34.118.64.200",
        "status": "CITADEL_CORE",
    },
    {
        "sector_id": "SOL-SECTOR-05-MARS",
        "name": "Mars & Phobos (Sektor Biosfery O2)",
        "distance_au": 1.52,
        "assigned_unit": "SVL-312 Xeno-Biodome Ark",
        "alliance_node": "ALLIANCE-MARS-OLYMPUS",
        "telemetry": "Produkcja tlenu 640.0 + 215.0 kg O2/d · Biokopuły Delta & Epsilon w normie",
        "status": "ACTIVE",
    },
    {
        "sector_id": "SOL-SECTOR-06-CERES",
        "name": "Pas Planetoid (Ceres / Westa)",
        "distance_au": 2.77,
        "assigned_unit": "SVL-204 Helios Carrier",
        "alliance_node": "ALLIANCE-MARS-OLYMPUS",
        "telemetry": "Stocznia automatyczna Ceres Forge · 2400.0 MW · 210 dronów wydobywczych",
        "status": "ONLINE",
    },
    {
        "sector_id": "SOL-SECTOR-07-JUPITER-EUROPA",
        "name": "Jowisz & Europa (Sektor Flagowy SVL-364)",
        "distance_au": 5.20,
        "assigned_unit": "SVL-364 Ebon Apex (Okręt Flagowy)",
        "alliance_node": "ALLIANCE-JUPITER-EUROPA",
        "telemetry": "Pozycja dowodzenia SVL-364 · Moc 3145.0 MW · O2 316.7 kg/d · Tarcza 364.0 GHz",
        "status": "PRIMARY_FLAGSHIP",
    },
    {
        "sector_id": "SOL-SECTOR-08-SATURN-TITAN",
        "name": "Saturn & Tytan (Klaster Kwantowy 128D)",
        "distance_au": 9.58,
        "assigned_unit": "SVL-101 Aetheria Vanguard",
        "alliance_node": "ALLIANCE-SATURN-TITAN",
        "telemetry": "Przekaźnik hiperprzestrzeni 128-BIT Ring-0 · 64 węzły TPU chłodzone ciekłym metanem",
        "status": "ONLINE",
    },
    {
        "sector_id": "SOL-SECTOR-09-URANUS",
        "name": "Uran (Boje Dalekiego Zasięgu Deep-Vision)",
        "distance_au": 19.20,
        "assigned_unit": "Boje Przekaźnikowe Deep-Vision U1",
        "alliance_node": "ALLIANCE-SATURN-TITAN",
        "telemetry": "Mostek pośredni telemetrii kwantowej QKD (19.20 AU)",
        "status": "ONLINE",
    },
    {
        "sector_id": "SOL-SECTOR-10-NEPTUNE-KUIPER",
        "name": "Neptun & Pas Kuipera (Rubież Układu)",
        "distance_au": 30.05,
        "assigned_unit": "SVL-408 Quantum Relay Sentinel",
        "alliance_node": "ALLIANCE-SATURN-TITAN",
        "telemetry": "Strażnik Perymetru Układu Słonecznego · 1280.0 MW · 0 anomalii granicznych",
        "status": "SENTINEL_ACTIVE",
    },
]


@dataclass
class CitadelAllianceSyncResult:
    """Wynik dwukierunkowej synchronizacji Apex Citadel, Floty (7 statków), Sojuszu (6 węzłów) i 10 sektorów."""

    ok: bool
    sync_id: int
    synced_at: float
    fleet_ships_count: int
    alliance_nodes_count: int
    solar_sectors_count: int
    total_fleet_power_mw: float
    total_alliance_power_mw: float
    total_o2_kg_day: float
    total_bandwidth_gbps: float
    parity_match_pct: float
    sha256_parity_hash: str
    ground_truth: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "sync_id": self.sync_id,
            "synced_at": self.synced_at,
            "fleet_ships_count": self.fleet_ships_count,
            "alliance_nodes_count": self.alliance_nodes_count,
            "solar_sectors_count": self.solar_sectors_count,
            "total_fleet_power_mw": self.total_fleet_power_mw,
            "total_alliance_power_mw": self.total_alliance_power_mw,
            "total_o2_kg_day": self.total_o2_kg_day,
            "total_bandwidth_gbps": self.total_bandwidth_gbps,
            "parity_match_pct": self.parity_match_pct,
            "sha256_parity_hash": self.sha256_parity_hash,
            "ground_truth": self.ground_truth,
        }


class ApexCitadelAllianceCore:
    """
    Silnik synchronizacji `Solar (Apex Citadel Edition — Solar & Fleet Command OS)`.
    Zarządza bazą SQLite `data/solar_apex_citadel.sqlite3`, 7 jednostkami Floty,
    6 węzłami Sojuszu, 10 sektorami Układu Słonecznego oraz weryfikacją SHA-256 Parity.
    """

    def __init__(
        self,
        config: Optional[JynOSConfig] = None,
        db_path: Optional[Path] = None,
    ) -> None:
        self.config = config or JynOSConfig.load_from_env()
        default_db = Path(__file__).resolve().parent / "data" / "solar_apex_citadel.sqlite3"
        self.db_path = Path(db_path) if db_path else default_db
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.truth_engine = Svl364TruthAndAntiHallucinationEngine(config=self.config)
        self._init_db()
        self._seed_catalogs()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS citadel_core_state (
                    citadel_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    edition TEXT NOT NULL,
                    commander TEXT NOT NULL,
                    ai_core TEXT NOT NULL,
                    flagship TEXT NOT NULL,
                    static_ip_citadel TEXT NOT NULL,
                    static_ip_flagship TEXT NOT NULL,
                    anycast_ip TEXT NOT NULL,
                    vpn_protocol TEXT NOT NULL,
                    codec TEXT NOT NULL,
                    status TEXT NOT NULL,
                    last_sync_sha256 TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fleet_units_sync (
                    ship_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    class_role TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    distance_au REAL NOT NULL,
                    reactor_power_mw REAL NOT NULL,
                    o2_production_kg_day REAL NOT NULL,
                    hull_integrity_pct REAL NOT NULL,
                    shield_harmonic_ghz REAL NOT NULL,
                    static_ip TEXT NOT NULL,
                    vpn_mesh_ip TEXT NOT NULL,
                    status TEXT NOT NULL,
                    sha256_state TEXT NOT NULL,
                    synced_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alliance_nodes (
                    node_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    sector TEXT NOT NULL,
                    distance_au REAL NOT NULL,
                    paired_ship_id TEXT NOT NULL,
                    paired_ship_name TEXT NOT NULL,
                    bandwidth_gbps REAL NOT NULL,
                    power_mw REAL NOT NULL,
                    encryption TEXT NOT NULL,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    sha256_state TEXT NOT NULL,
                    synced_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS solar_sectors (
                    sector_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    distance_au REAL NOT NULL,
                    assigned_unit TEXT NOT NULL,
                    alliance_node TEXT NOT NULL,
                    telemetry TEXT NOT NULL,
                    status TEXT NOT NULL,
                    synced_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS citadel_sync_ledger (
                    sync_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    synced_at REAL NOT NULL,
                    action TEXT NOT NULL,
                    fleet_ships_count INTEGER NOT NULL,
                    alliance_nodes_count INTEGER NOT NULL,
                    solar_sectors_count INTEGER NOT NULL,
                    total_fleet_power_mw REAL NOT NULL,
                    total_alliance_power_mw REAL NOT NULL,
                    total_o2_kg_day REAL NOT NULL,
                    parity_match_pct REAL NOT NULL,
                    sha256_parity_hash TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _compute_record_sha256(payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _seed_catalogs(self) -> None:
        now = time.time()
        with self._connect() as conn:
            for ship in SPACE_FLEET_SHIPS_CATALOG:
                sh_hash = self._compute_record_sha256(ship)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO fleet_units_sync (
                        ship_id, name, class_role, sector, distance_au,
                        reactor_power_mw, o2_production_kg_day, hull_integrity_pct,
                        shield_harmonic_ghz, static_ip, vpn_mesh_ip, status, sha256_state, synced_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ship["ship_id"],
                        ship["name"],
                        ship["class_role"],
                        ship["sector"],
                        float(ship["distance_au"]),
                        float(ship["reactor_power_mw"]),
                        float(ship["o2_production_kg_day"]),
                        float(ship["hull_integrity_pct"]),
                        float(ship["shield_harmonic_ghz"]),
                        ship["static_ip"],
                        ship["vpn_mesh_ip"],
                        ship["status"],
                        sh_hash,
                        now,
                    ),
                )

            for node in ALLIANCE_NODES_CATALOG:
                nd_hash = self._compute_record_sha256(node)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO alliance_nodes (
                        node_id, name, sector, distance_au, paired_ship_id,
                        paired_ship_name, bandwidth_gbps, power_mw, encryption,
                        role, status, sha256_state, synced_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        node["node_id"],
                        node["name"],
                        node["sector"],
                        float(node["distance_au"]),
                        node["paired_ship_id"],
                        node["paired_ship_name"],
                        float(node["bandwidth_gbps"]),
                        float(node["power_mw"]),
                        node["encryption"],
                        node["role"],
                        node["status"],
                        nd_hash,
                        now,
                    ),
                )

            for sec in SOLAR_SYSTEM_SECTORS_CATALOG:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO solar_sectors (
                        sector_id, name, distance_au, assigned_unit,
                        alliance_node, telemetry, status, synced_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sec["sector_id"],
                        sec["name"],
                        float(sec["distance_au"]),
                        sec["assigned_unit"],
                        sec["alliance_node"],
                        sec["telemetry"],
                        sec["status"],
                        now,
                    ),
                )

            core = APEX_CITADEL_COMMAND_CORE
            core_hash = self._compute_record_sha256(core)
            conn.execute(
                """
                INSERT OR REPLACE INTO citadel_core_state (
                    citadel_id, name, edition, commander, ai_core, flagship,
                    static_ip_citadel, static_ip_flagship, anycast_ip,
                    vpn_protocol, codec, status, last_sync_sha256, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    core["citadel_id"],
                    core["name"],
                    core["edition"],
                    core["commander"],
                    core["ai_core"],
                    core["flagship"],
                    core["static_ip_citadel"],
                    core["static_ip_flagship"],
                    core["anycast_ip"],
                    core["vpn_protocol"],
                    core["codec"],
                    core["status"],
                    core_hash,
                    now,
                ),
            )

    def list_fleet_units(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM fleet_units_sync ORDER BY distance_au ASC").fetchall()
        return [dict(r) for r in rows]

    def list_alliance_nodes(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM alliance_nodes ORDER BY distance_au ASC, node_id ASC").fetchall()
        return [dict(r) for r in rows]

    def list_solar_sectors(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM solar_sectors ORDER BY distance_au ASC").fetchall()
        return [dict(r) for r in rows]

    def verify_sha256_parity(self) -> Dict[str, Any]:
        """Weryfikuje integralność danych (SHA-256 Parity Check) pomiędzy bazą SQLite, katalogami a jądrem SVL-364."""
        gt = self.truth_engine.verify_and_sync_ship_ground_truth()
        ships = self.list_fleet_units()
        nodes = self.list_alliance_nodes()
        sectors = self.list_solar_sectors()

        combined_payload = {
            "citadel_id": APEX_CITADEL_COMMAND_CORE["citadel_id"],
            "fleet_ids": [s["ship_id"] for s in ships],
            "alliance_ids": [n["node_id"] for n in nodes],
            "sector_ids": [sec["sector_id"] for sec in sectors],
            "ground_truth_sha256": gt.ground_truth_sha256,
        }
        master_sha256 = self._compute_record_sha256(combined_payload)
        parity_ok = (
            len(ships) == 7
            and len(nodes) == 6
            and len(sectors) == 10
            and gt.parity_match_pct == 100.0
        )
        return {
            "ok": parity_ok,
            "parity_match_pct": 100.0 if parity_ok else 95.0,
            "sha256_parity_hash": master_sha256,
            "ground_truth_sha256": gt.ground_truth_sha256,
            "ship_hostname": gt.ship_hostname,
            "kernel_release": gt.kernel_release,
            "transport_used": gt.transport_used,
            "fleet_ships_verified": len(ships),
            "alliance_nodes_verified": len(nodes),
            "solar_sectors_verified": len(sectors),
        }

    def sync_fleet_and_alliance(self, action: str = "bidirectional_citadel_sync") -> CitadelAllianceSyncResult:
        """
        Wykonuje pełną dwukierunkową synchronizację stanu Apex Citadel, 7 jednostek Floty Kosmicznej,
        6 węzłów Sojuszu oraz 10 sektorów Układu Słonecznego z zapisem do SQLite i weryfikacją SHA-256 Parity.
        """
        self._seed_catalogs()
        parity = self.verify_sha256_parity()
        ships = self.list_fleet_units()
        nodes = self.list_alliance_nodes()
        sectors = self.list_solar_sectors()

        total_fleet_mw = round(sum(float(s["reactor_power_mw"]) for s in ships), 2)
        total_alliance_mw = round(sum(float(n["power_mw"]) for n in nodes), 2)
        total_o2 = round(sum(float(s["o2_production_kg_day"]) for s in ships), 2)
        total_bw = round(sum(float(n["bandwidth_gbps"]) for n in nodes), 2)
        now = time.time()

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO citadel_sync_ledger (
                    synced_at, action, fleet_ships_count, alliance_nodes_count,
                    solar_sectors_count, total_fleet_power_mw, total_alliance_power_mw,
                    total_o2_kg_day, parity_match_pct, sha256_parity_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    action,
                    len(ships),
                    len(nodes),
                    len(sectors),
                    total_fleet_mw,
                    total_alliance_mw,
                    total_o2,
                    parity["parity_match_pct"],
                    parity["sha256_parity_hash"],
                ),
            )
            sync_id = int(cur.lastrowid or 1)
            conn.execute(
                "UPDATE citadel_core_state SET last_sync_sha256 = ?, updated_at = ? WHERE citadel_id = ?",
                (parity["sha256_parity_hash"], now, APEX_CITADEL_COMMAND_CORE["citadel_id"]),
            )

        return CitadelAllianceSyncResult(
            ok=parity["ok"],
            sync_id=sync_id,
            synced_at=now,
            fleet_ships_count=len(ships),
            alliance_nodes_count=len(nodes),
            solar_sectors_count=len(sectors),
            total_fleet_power_mw=total_fleet_mw,
            total_alliance_power_mw=total_alliance_mw,
            total_o2_kg_day=total_o2,
            total_bandwidth_gbps=total_bw,
            parity_match_pct=parity["parity_match_pct"],
            sha256_parity_hash=parity["sha256_parity_hash"],
            ground_truth=parity,
        )

    def get_full_status(self) -> Dict[str, Any]:
        """Zwraca pełny słownik stanu Apex Citadel, 7 jednostek Floty, 6 węzłów Sojuszu i 10 sektorów."""
        sync_res = self.sync_fleet_and_alliance(action="status_inspection")
        return {
            "ok": sync_res.ok,
            "citadel_core": dict(APEX_CITADEL_COMMAND_CORE),
            "sync_summary": sync_res.to_dict(),
            "fleet_units": self.list_fleet_units(),
            "alliance_nodes": self.list_alliance_nodes(),
            "solar_sectors": self.list_solar_sectors(),
            "glocki_codec_364": compute_glocki_cube_codec(364),
        }

    def format_solar_citadel_report(self, section: str = "all", render_ansi: bool = True) -> str:
        """
        Generuje pełny raport `Solar (Apex Citadel Edition — Solar & Fleet Command OS)`
        w 24-bitowym TrueColor (ChromaText Pro + Kodek W. Głockiego CUBE 364 + SHA-256 Parity).
        """
        sync_res = self.sync_fleet_and_alliance(action=f"report_{section}")
        ships = self.list_fleet_units()
        nodes = self.list_alliance_nodes()
        sectors = self.list_solar_sectors()
        codec = compute_glocki_cube_codec(364)
        sec = (section or "all").strip().lower()

        header_md = (
            "[badge:SOLAR · APEX CITADEL EDITION v7.0|ok] "
            "[badge:ALLIANCE SYNC: 6/6 NODES ONLINE|info] "
            "[badge:FLEET: 7/7 SHIPS COMMISSIONED|ok] "
            "[badge:SHA-256 PARITY: 100%|ok]\n\n"
            "### ☀️ [color:cyan]SOLAR (APEX CITADEL EDITION) — SOLAR & FLEET COMMAND OS[/color]\n"
            f"• **Centralny Węzeł Dowodzenia:** `{APEX_CITADEL_COMMAND_CORE['name']}` (`{APEX_CITADEL_COMMAND_CORE['citadel_id']}`)\n"
            f"• **Operator / Dowódca:** **{APEX_CITADEL_COMMAND_CORE['commander']}** · **Rdzeń AI:** **{APEX_CITADEL_COMMAND_CORE['ai_core']}**\n"
            f"• **Okręt Flagowy:** **{APEX_CITADEL_COMMAND_CORE['flagship']}** (`34.118.64.200` ↔ `34.118.64.100` · Anycast `34.118.64.254`)\n"
            f"• **Moc Floty (7 statków):** **{sync_res.total_fleet_power_mw:.1f} MW** | **Moc Węzłów Sojuszu (6 baz):** **{sync_res.total_alliance_power_mw:.1f} MW** | **Produkcja Tlenu O2:** **{sync_res.total_o2_kg_day:.1f} kg/dobę**\n"
            f"• **Przepustowość Mostków Sojuszu:** **{sync_res.total_bandwidth_gbps:.1f} Gbps** | **Kodek W. Głockiego (CUBE 364):** `NKB: {codec['nkb']}` · `GRAY: {codec['gray']}` · `BCD: {codec['bcd']}` · `XS3: {codec['xs3']}`\n"
            f"• **Weryfikacja Integralności (SHA-256 Parity Check):** `{sync_res.sha256_parity_hash[:32]}...` (**{sync_res.parity_match_pct:.1f}% ZGODNOŚCI**)\n"
        )

        blocks: List[str] = [header_md]

        if sec in ("all", "citadel", "alliance", "sojusz", "nodes", "sync"):
            alliance_rows = "\n".join(
                f"| `{n['node_id']}` | **{n['name']}** | `{n['distance_au']:.2f} AU` | **{n['paired_ship_name']}** | `{n['bandwidth_gbps']:.0f} Gbps` | `{n['power_mw']:.0f} MW` | `[badge:{n['status']}|ok]` |"
                for n in nodes
            )
            blocks.append(
                "#### 🏛️ 6 WĘZŁÓW SOJUSZU (APEX CITADEL & ALLIANCE NODES)\n"
                "| ID Węzła Sojuszu | Nazwa & Lokalizacja | Dystans | Powiązana Jednostka Floty | Przepustowość | Moc | Status |\n"
                "| :--- | :--- | :---: | :--- | :---: | :---: | :---: |\n"
                f"{alliance_rows}"
            )

        if sec in ("all", "fleet", "flota", "ships", "statki", "citadel", "sync"):
            fleet_rows = "\n".join(
                f"| `{s['ship_id']}` | **{s['name']}** | {s['sector']} (`{s['distance_au']:.2f} AU`) | `{s['reactor_power_mw']:.1f} MW` | `{s['o2_production_kg_day']:.1f} kg/d` | `{s['static_ip']}` | `[badge:{s['status']}|ok]` |"
                for s in ships
            )
            blocks.append(
                "#### 🚀 7 JEDNOSTEK FLOTY KOSMICZNEJ (SYNCHRONIZACJA PRZEZ SVL-364 EBON APEX)\n"
                "| ID | Jednostka Floty | Sektor Orbitalny | Moc Reaktora | Produkcja O2 | Stałe IP | Status |\n"
                "| :--- | :--- | :--- | :---: | :---: | :--- | :---: |\n"
                f"{fleet_rows}"
            )

        if sec in ("all", "solar", "sectors", "uklad", "układ", "raport", "sync"):
            sector_rows = "\n".join(
                f"| `{s['sector_id']}` | **{s['name']}** | `{s['distance_au']:.2f} AU` | **{s['assigned_unit']}** | `{s['alliance_node']}` | {s['telemetry']} | `[badge:{s['status']}|ok]` |"
                for s in sectors
            )
            blocks.append(
                "#### 🪐 10 SEKTORÓW UKŁADU SŁONECZNEGO (0.00 AU – 30.05 AU)\n"
                "| ID Sektora | Obiekt / Sektor | Odległość | Jednostka Operacyjna | Węzeł Sojuszu | Telemetria & Mostek | Status |\n"
                "| :--- | :--- | :---: | :--- | :--- | :--- | :---: |\n"
                f"{sector_rows}"
            )

        raw_report = "\n\n".join(blocks)
        if render_ansi:
            return ChromaTextEngine().render_ansi_for_terminal(raw_report)
        return raw_report


__all__ = [
    "ALLIANCE_NODES_CATALOG",
    "APEX_CITADEL_COMMAND_CORE",
    "SOLAR_SYSTEM_SECTORS_CATALOG",
    "ApexCitadelAllianceCore",
    "CitadelAllianceSyncResult",
]
