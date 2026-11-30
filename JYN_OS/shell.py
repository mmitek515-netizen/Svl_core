"""Interaktywna powłoka systemowa JYN_OS v3.0 dla statku SVL-364 z nowym modułem czatu bez strumieniowania."""

from __future__ import annotations

import cmd
import json
import os
import urllib.request
from typing import Dict, List, Optional

from .chat_engine import JynChatEngine
from .config import JynOSConfig, resolve_auth_token
from .mcp_client import SvlMcpClient
from .ollama_client import SvlOllamaClient
from .ssh_client import Svl364SshClient
from .telemetry import SvlShipTelemetry


# Kolory terminalowe ANSI
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
MAGENTA = "\033[95m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


class JynOSShell(cmd.Cmd):
    """Główna powłoka interaktywna klienta JYN_OS dedykowana Operatorowi Mateuszowi Mitkowi."""

    intro = f"""
{CYAN}{BOLD}================================================================================{RESET}
{MAGENTA}{BOLD}   ✦ JYN_OS v3.0 · KLIENT SYSTEMOWY I MOSTEK STATKU SVL-364 EBON APEX ✦{RESET}
{CYAN}   Rdzeń AI: Jyn Mitek · Operator: Mateusz Mitek · Czat PL (stream=OFF){RESET}
{DIM}   Wpisz '{BOLD}help{RESET}{DIM}' dla listy komend, '{BOLD}status{RESET}{DIM}' dla audytu lub pisz bezpośrednio do Jyn.{RESET}
{CYAN}{BOLD}================================================================================{RESET}
"""
    prompt = f"{CYAN}{BOLD}JYN_OS [SVL-364]{RESET}{BOLD}❯{RESET} "

    def __init__(self, config: Optional[JynOSConfig] = None):
        super().__init__()
        self.config = config or JynOSConfig.load_from_env()
        self.ssh = Svl364SshClient(self.config)
        self.mcp = SvlMcpClient(self.config)
        self.ollama = SvlOllamaClient(self.config)
        self.telemetry = SvlShipTelemetry(self.config, self.ssh)
        self.chat_engine = JynChatEngine(config=self.config, ollama=self.ollama)

    @property
    def chat_history(self) -> List[Dict[str, str]]:
        return self.chat_engine.history

    @chat_history.setter
    def chat_history(self, value: List[Dict[str, str]]) -> None:
        self.chat_engine.history = list(value)

    def do_status(self, arg: str) -> None:
        """status — Wyświetla pełny audyt połączeń ze statkiem SVL-364 (SSH, MCP, Ollama :11434/:11435)."""
        print(f"\n{BOLD}🔍 [AUDYT INFRASTRUKTURY SVL-364 / JYN_OS]{RESET}\n")

        print(f"   Konto AI: {self.chat_engine.identity.account_id} · kanał: {self.chat_engine.identity.channel_id}")

        # 1. SSH
        key_info = self.ssh.get_key_status()
        profile_info = self.ssh.check_ssh_config_profile()
        print(f"{CYAN}{BOLD}1. Mostek OpenSSH (Statek SVL-364):{RESET}")
        print(f"   • Profil docelowy : {BOLD}{self.config.ssh_profile}{RESET} (port: {self.config.ssh_port})")
        print(f"   • Klucz Ed25519   : {key_info['key_path']} [{'Zainstalowany' if key_info['private_key_exists'] else 'Brak pliku'}]")
        print(f"   • Konfiguracja SSH: {profile_info['config_file']} [{'Skonfigurowany' if profile_info['configured'] else 'Nieskonfigurowany'}]")

        probe = self.ssh.execute_command("uname -r", timeout=2.5)
        if probe.success:
            print(f"   • Połączenie SSH  : {GREEN}ONLINE{RESET} (Kernel: {probe.stdout.strip()})")
        else:
            print(f"   • Połączenie SSH  : {YELLOW}Czeka na zestawienie / nieosiągalny{RESET} ({probe.stderr.strip() or 'brak odpowiedzi'})")

        # 2. Federacja MCP
        print(f"\n{CYAN}{BOLD}2. Federacja Serwerów MCP (Model Context Protocol):{RESET}")
        mcp_probes = self.mcp.probe_all_endpoints()
        for name, info in mcp_probes.items():
            st_color = GREEN if info["online"] else RED
            print(f"   • {name:38}: {st_color}{info['status']}{RESET} ({info['url']})")

        # 3. Silnik Ollama
        print(f"\n{CYAN}{BOLD}3. Jednostka Obliczeniowa AI Ollama (Strumieniowanie: WYŁĄCZONE):{RESET}")
        ship_ollama = self.ollama.check_node_status(self.config.ship_ollama_url)
        st_color = GREEN if ship_ollama["online"] else RED
        status_txt = f"ONLINE (v{ship_ollama['version']})" if ship_ollama["online"] else "OFFLINE"
        print(f"   • Pokładowa Ollama SVL-364 (:11435): {st_color}{status_txt}{RESET}")
        print(f"     └─ Model domyślny                : {BOLD}{self.config.ship_model}{RESET} [{'OBECNY' if ship_ollama['apex_present'] else 'Brak'}]")
        if ship_ollama["installed_models"]:
            print(f"     └─ Modele pokładowe ({len(ship_ollama['installed_models']):2d})         : {', '.join(ship_ollama['installed_models'][:6])}...")

        local_ollama = self.ollama.check_node_status(self.config.local_ollama_url)
        loc_color = GREEN if local_ollama["online"] else YELLOW
        loc_txt = f"ONLINE (v{local_ollama['version']})" if local_ollama["online"] else "OFFLINE"
        print(f"   • Lokalna Ollama (:11434)          : {loc_color}{loc_txt}{RESET}")
        if local_ollama["installed_models"]:
            print(f"     └─ Zainstalowane wagi ({len(local_ollama['installed_models']):2d})       : {', '.join(local_ollama['installed_models'][:6])}...")
            print(f"     └─ Model Vision ({self.config.vision_model}): {'✅ ZAINSTALOWANY' if local_ollama['vision_present'] else 'Dostępny na żądanie'}")

        # 4. Google Services, OpenAI Business, ChromaText, Static IP & HA VPN Hub ($23,000.00 USD · 23 moduły)
        hub = self.chat_engine._get_google_hub()
        rep = hub.get_full_status_report()
        w = rep["wallet"]
        net = rep["static_ip_vpn_security"]
        print(f"\n{CYAN}{BOLD}4. Google Services, OpenAI Business, ChromaText, Static IP & HA VPN Hub ($1,000/moduł):{RESET}")
        print(f"   • Aktywne moduły i kanały AI       : {GREEN}ONLINE ({rep['services_count']}/23 AKTYWNYCH){RESET}")
        print(f"   • Portfel operacyjny Vault         : {GREEN}${w['balance_usd']:.2f} USD{RESET} (doładowano: ${w['total_topped_up_usd']:.2f} USD)")
        print(f"   • Stałe IP (JYN_OS Local Core)     : {GREEN}{net['jyn_os_static_ip']}{RESET} (VPC: 10.240.1.10 · VPN: 10.240.0.1 · DNS: {self.config.google_dns_domain_jyn})")
        print(f"   • Stałe IP (Statek SVL-364 Ship)   : {GREEN}{net['ship_svl364_static_ip']}{RESET} (VPC: 10.240.2.20 · VPN: 10.240.0.2 · DNS: {self.config.google_dns_domain_ship})")
        print(f"   • Global Anycast & Tunel HA VPN    : {GREEN}Anycast {net['anycast_global_ipv4']} · {net['vpn_tunnel_status']}{RESET}")
        print(f"   • Tarcza Bezpieczeństwa Google     : {GREEN}HA VPN + BeyondCorp Zero-Trust IAP + Cloud Armor/IDS + Cloud HSM/KMS + SCC Premium{RESET}")
        print(f"   • Dodatkowe API (SECONDARY $1,000) : {GREEN}OpenAI REST API v1 + ChatGPT Business (gpt-4.1/o3-pro) + Codex + ChatGPT Work{RESET}")
        print(f"   • Silnik Kolorów & Formatowania AI : {GREEN}ChromaText Pro 24-bit TrueColor + Rich + Pygments + Kodek Głockiego CUBE 364{RESET}")

        # 5. Profile i Awatary (Jyn AI + Operator Mateusz Mitek — Lucy MacLean z Fallout)
        from .avatar_client import get_avatar_state
        av_st = get_avatar_state()
        jyn_av = av_st.get("jyn_avatar") or {}
        op_av = av_st.get("operator_avatar") or {}
        print(f"\n{CYAN}{BOLD}5. Profile i Awatary (AI Catalog & Operator Fallout Vault 33):{RESET}")
        print(f"   • Awatar Operatora (Mateusz Mitek) : {GREEN}{op_av.get('title', 'Lucy MacLean — Fallout')}{RESET} [{op_av.get('character', 'Vault 33')}]")
        print(f"   • Awatar AI (Jyn Mitek / SI_1)     : {GREEN}{jyn_av.get('title', 'Jyn Mitek — Neural Core')}{RESET} [{jyn_av.get('style', 'Cybernetic AI')}]")
        print()

    def do_ssh(self, arg: str) -> None:
        """ssh [polecenie] — Wykonuje polecenie na statku SVL-364 lub otwiera interaktywną powłokę."""
        cmd_text = arg.strip()
        if not cmd_text:
            print(f"{YELLOW}Uruchamianie bezpośredniej sesji terminalowej SSH ze statkiem...{RESET}")
            self.ssh.launch_interactive_shell()
            return

        print(f"{DIM}Wykonywanie na statku [{self.config.ssh_profile}]: {cmd_text}{RESET}")
        res = self.ssh.execute_command(cmd_text)
        if res.success:
            print(res.stdout, end="" if res.stdout.endswith("\n") else "\n")
        else:
            print(f"{RED}❌ Błąd wykonania (kod {res.exit_code}):{RESET}\n{res.stderr}")

    def do_exec(self, arg: str) -> None:
        """exec <polecenie> — Bezpośrednie wykonanie polecenia na statku SVL-364 przez SSH."""
        cmd_text = arg.strip()
        if not cmd_text:
            print(f"{YELLOW}Użycie: exec <komenda linux>{RESET}")
            return
        self.do_ssh(cmd_text)

    def do_telemetry(self, arg: str) -> None:
        """telemetry — Pobiera i wyświetla aktualną telemetrię techniczną statku SVL-364."""
        print(f"\n{CYAN}{BOLD}🛰️  [TELEMETRIA POKŁADOWA STATKU SVL-364 EBON APEX]{RESET}\n")
        live = self.telemetry.fetch_live_ssh_telemetry()
        if live["available"]:
            print(f"• Host     : {GREEN}{live['host']}{RESET}")
            print(f"• Kernel   : {live['uname']}")
            print(f"• Uptime   : {live['uptime']}")
            print(f"• Obciążenie: {live['load']}")
            print(f"\n{BOLD}Pamięć RAM:{RESET}\n{live['memory']}\n")
            print(f"{BOLD}Dysk główny (/):{RESET}\n{live['disk']}\n")
            print(f"{BOLD}Interfejsy sieciowe:{RESET}\n{live['network']}\n")
        else:
            print(f"{YELLOW}⚠️  Brak bezpośredniego odczytu z węzła SSH:{RESET} {live['error']}")
            print("Sprawdzam buforowaną telemetrię z bramy API...")
            api = self.telemetry.fetch_api_telemetry()
            if api["available"]:
                print(f"{GREEN}Pobrano dane telemetryczne z: {api['source']}{RESET}")
                print(api["data"])
            else:
                print(f"{RED}Brak dostępnych danych telemetrycznych.{RESET}")
        print()

    def do_ollama(self, arg: str) -> None:
        """ollama [status|target|model|vision|pull|install|fix|warmup|chat|list|catalog|clear] — Zarządzanie Ollamą."""
        parts = arg.strip().split(maxsplit=1)
        subcmd = parts[0].lower() if parts else "status"
        extra = parts[1] if len(parts) > 1 else ""

        if subcmd == "status":
            target = extra.strip().lower() if extra else ""
            print(f"\n{CYAN}{BOLD}--- Stan węzłów obliczeniowych Ollama (Strumieniowanie: WYŁĄCZONE) ---{RESET}")
            print(f"Aktywny cel JYN_OS: {BOLD}{self.config.active_ollama_target.upper()}{RESET} (domyślny model: {BOLD}{self.config.get_active_model()}{RESET})\n")

            if target in ("", "local", "11434"):
                loc_st = self.ollama.check_node_status(self.config.local_ollama_url)
                print(f"🖥️  {BOLD}Lokalny węzeł Ollama (:11434):{RESET}")
                print(f"   └─ Status        : {GREEN if loc_st['online'] else RED}{'ONLINE' if loc_st['online'] else 'OFFLINE'}{RESET}")
                if loc_st["online"]:
                    print(f"   └─ Wersja        : v{loc_st['version']}")
                    print(f"   └─ Modele        : {', '.join(loc_st['installed_models']) or 'brak zainstalowanych modeli'}")
                    print(f"   └─ Model Apex    : {'✅ Dostępny' if loc_st['apex_present'] else 'Brak (uruchom: ollama fix)'}")
                else:
                    print(f"   └─ Diagnostyka   : {loc_st['error']} (uruchom: ollama fix)")
                print()

            if target in ("", "ship", "11435"):
                ship_st = self.ollama.check_node_status(self.config.ship_ollama_url)
                print(f"🛰️  {BOLD}Węzeł pokładowy SVL-364 (:11435):{RESET}")
                print(f"   └─ Status        : {GREEN if ship_st['online'] else RED}{'ONLINE' if ship_st['online'] else 'OFFLINE'}{RESET}")
                if ship_st["online"]:
                    print(f"   └─ Wersja        : v{ship_st['version']}")
                    print(f"   └─ Modele        : {', '.join(ship_st['installed_models'][:6])} (łącznie: {len(ship_st['installed_models'])})")
                    print(f"   └─ Model Apex    : {'✅ Dostępny' if ship_st['apex_present'] else 'Brak'}")
                else:
                    print(f"   └─ Diagnostyka   : {ship_st['error']}")
                print()

        elif subcmd in ("target", "switch"):
            tgt = extra.strip().lower()
            if tgt in ("local", "11434"):
                self.config.set_active_target("local")
                print(f"\n{GREEN}✔ Przełączono aktywny węzeł Ollama na: LOKALNY (:11434){RESET}")
                print(f"Aktywny model: {self.config.get_active_model()}\n")
            elif tgt in ("ship", "11435", "remote", "svl364"):
                self.config.set_active_target("ship")
                print(f"\n{GREEN}✔ Przełączono aktywny węzeł Ollama na: POKŁADOWY SVL-364 (:11435){RESET}")
                print(f"Aktywny model: {self.config.get_active_model()}\n")
            else:
                print(f"{YELLOW}Podaj cel przełączenia: ollama target local  LUB  ollama target ship{RESET}")

        elif subcmd in ("model", "use"):
            chosen = extra.strip()
            if not chosen:
                print(f"Bieżący aktywny model: {BOLD}{self.config.get_active_model()}{RESET}")
                print("Użycie: ollama model <nazwa_modelu> (np. ollama model qwen2.5:7b)")
                return
            if self.config.active_ollama_target == "local":
                self.config.local_model = chosen
            else:
                self.config.ship_model = chosen
            print(f"\n{GREEN}✔ Ustawiono aktywny model na: {BOLD}{chosen}{RESET}\n")

        elif subcmd in ("install", "fix", "repair"):
            print(f"\n{CYAN}⚡ Naprawa i optymalizacja silnika Ollama oraz profilu Apex...{RESET}")
            res = self.ollama.install_local_ollama(ensure_models=True)
            if res.get("success"):
                print(f"{GREEN}✔ Lokalny silnik Ollama jest aktywny, rozgrzany i gotowy (:11434).{RESET}")
                print(f"Wersja: v{res.get('version')} | Plik binarny: {res.get('binary')}")
                print(f"Zainstalowane modele: {', '.join(res.get('models', [])) or 'brak'}\n")
            else:
                print(f"{RED}❌ Błąd podczas uruchamiania/naprawy Ollamy:{RESET} {res.get('error')}\n")

        elif subcmd in ("warmup", "rozgrzej"):
            print(f"\n{CYAN}🔥 Ładowanie modelu do pamięci RAM (keep_alive=-1)...{RESET}")
            res = self.ollama.warm_up()
            if res.get("success"):
                print(f"{GREEN}✔ Model {res.get('model')} zablokowany w RAM na węźle {res.get('endpoint')}.{RESET}\n")
            else:
                print(f"{RED}❌ Błąd rozgrzewania:{RESET} {res.get('error')}\n")

        elif subcmd == "pull":
            model_to_pull = extra.strip() or self.config.get_active_model()
            print(f"\n{CYAN}⏳ Pobieranie modelu '{model_to_pull}' do lokalnego węzła Ollama (:11434)...{RESET}")
            res = self.ollama.pull_model(model_to_pull, url=self.config.local_ollama_url)
            if res.get("success"):
                print(f"{GREEN}✔ Model {model_to_pull} został pomyślnie zainstalowany!{RESET}\n")
            else:
                print(f"{RED}❌ Błąd pobierania:{RESET} {res.get('error')}\n")

        elif subcmd in ("vision", "image"):
            vparts = extra.strip().split(maxsplit=1)
            if not vparts:
                print(f"{YELLOW}Użycie: ollama vision <ścieżka_do_obrazka> [pytanie]{RESET}")
                return
            img_path = vparts[0]
            vprompt = vparts[1] if len(vparts) > 1 else "Przeanalizuj ten obraz ze statku i opisz szczegółowo co na nim widać."
            print(f"\n{CYAN}👁️ [Analiza multimodalna modelem: {self.config.vision_model}...]{RESET}\n")
            res = self.ollama.chat_vision(prompt=vprompt, image_path=img_path)
            if res.get("success"):
                print(f"{GREEN}{BOLD}✦ Raport Wizyjny [{res['model']}]:{RESET}\n{res['response']}\n")
            else:
                print(f"{RED}❌ Błąd analizy wizyjnej:{RESET} {res.get('error')}\n")

        elif subcmd in ("catalog", "models"):
            print(f"\n{CYAN}{BOLD}Katalog 13 kanonicznych modeli pokładowych statku SVL-364:{RESET}\n")
            catalog = self.ollama.get_ship_models_catalog()
            for i, m in enumerate(catalog, 1):
                flag = f"{GREEN}★ GŁÓWNY{RESET}" if m.get("primary") else ("👁️ VISION" if "vision" in m["name"] else "  ")
                print(f"{i:2}. {BOLD}{m['name']:32}{RESET} [{m['parameter_size']:4}] {flag}")
                print(f"    Rola: {m['role']}")
            print()

        elif subcmd in ("chat", "ask"):
            prompt = extra.strip()
            if not prompt:
                print(f"{YELLOW}Podaj treść zapytania, np.: ollama chat 'Melduj gotowość systemów'{RESET}")
                return
            self._run_complete_chat(prompt)

        elif subcmd in ("clear", "reset-chat"):
            self.chat_engine.clear_history()
            print(f"\n{GREEN}✔ Wyczyszczono historię rozmowy sesji JYN_OS.{RESET}\n")

        elif subcmd == "list":
            target = extra.strip().lower() or self.config.active_ollama_target
            if target not in ("local", "11434", "ship", "11435", "remote", "svl364"):
                print(f"{YELLOW}Użycie: ollama list [local|ship]{RESET}")
                return
            local = target in ("local", "11434")
            url = self.config.local_ollama_url if local else self.config.ship_ollama_url
            label = "Lokalny (:11434)" if local else "Pokładowy SVL-364 (:11435)"
            st = self.ollama.check_node_status(url)
            if st["online"] and not st["error"]:
                print(f"\nZainstalowane modele na węźle {label} ({len(st['installed_models'])}):")
                for m in st["installed_models"]:
                    print(f" • {m}")
                print()
            else:
                print(f"{RED}Węzeł Ollama {label} nie odpowiada: {st['error']}{RESET}")

        else:
            print(f"{YELLOW}Dostępne polecenia: status, target [local|ship], model [nazwa], fix, warmup, vision <obraz> [tekst], install, pull [model], list, catalog, chat <tekst>, clear{RESET}")

    def do_mcp(self, arg: str) -> None:
        """mcp [ping|list|call <nazwa_narzędzia>] — Diagnostyka i sterowanie federacją serwerów MCP."""
        parts = arg.strip().split(maxsplit=1)
        subcmd = parts[0].lower() if parts else "ping"
        extra = parts[1] if len(parts) > 1 else ""

        if subcmd == "ping":
            print(f"\n{CYAN}{BOLD}Odpytywanie węzłów MCP:{RESET}")
            probes = self.mcp.probe_all_endpoints()
            for name, info in probes.items():
                col = GREEN if info["online"] else RED
                print(f" • {name:36}: {col}{info['status']}{RESET}")
            print()

        elif subcmd == "list":
            print(f"\n{CYAN}{BOLD}Wykrywanie narzędzi MCP w federacji...{RESET}")
            tools = self.mcp.list_tools()
            if not tools:
                print(f"{YELLOW}Brak aktywnych narzędzi (serwery MCP mogą być offline lub wymagać autoryzacji).{RESET}\n")
                return
            print(f"Odnaleziono {len(tools)} narzędzi:\n")
            for t in tools:
                print(f" • {BOLD}{t.get('name')}{RESET} ({t.get('_endpoint')})")
                print(f"   Opis: {t.get('description', 'Brak opisu')}")
            print()

        elif subcmd == "call":
            tool_name = extra.strip()
            if not tool_name:
                print(f"{YELLOW}Użycie: mcp call <nazwa_narzędzia>{RESET}")
                return
            print(f"Wywoływanie narzędzia MCP: {tool_name} ...")
            res = self.mcp.call_tool(tool_name)
            if res.get("success"):
                print(f"{GREEN}Wynik wywołania:{RESET}\n{res.get('result')}")
            else:
                print(f"{RED}Błąd:{RESET} {res.get('error')}")

        else:
            print(f"{YELLOW}Dostępne opcje mcp: ping, list, call <narzędzie>{RESET}")

    def do_reset(self, arg: str) -> None:
        """reset — Przywraca ustawienia fabryczne (Factory Reset) systemu SVL CoreOS 2 i JYN_OS."""
        parts = arg.strip().lower()
        if parts not in ("yes", "y", "tak", "force", "--force", "-f"):
            confirm = input(f"{YELLOW}⚠️  Czy na pewno chcesz przywrócić ustawienia fabryczne systemu SVL CoreOS 2? [t/N]: {RESET}").strip().lower()
            if confirm not in ("t", "tak", "y", "yes"):
                print("Anulowano przywracanie ustawień fabrycznych.")
                return

        print(f"\n{CYAN}⚙️  [JYN_OS] Wykonywanie procedury Factory Reset...{RESET}")
        token = resolve_auth_token(self.config.gateway_url)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "X-SVL-Operator-Token": token,
        }
        endpoints = [
            f"{self.config.gateway_url}/api/kernel/factory-reset",
            f"{self.config.backend_url}/api/py/kernel/factory-reset",
        ]
        success = False
        res_data = {}
        for url in endpoints:
            try:
                req = urllib.request.Request(url, data=json.dumps({"operatorToken": token}).encode(), headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=10.0) as r:
                    res_data = json.loads(r.read().decode())
                    if res_data.get("ok"):
                        success = True
                        break
            except Exception:
                continue

        if success:
            print(f"{GREEN}{BOLD}✅ Ustawienia fabryczne zostały pomyślnie przywrócone!{RESET}")
            print(f" • Status           : {res_data.get('status')}")
            print(f" • Nowa rewizja     : {res_data.get('serverRevision')}")
            print(f" • Zainicjalizowane : {res_data.get('modulesCount', 'komplet')} modułów systemowych")
            print("\nUruchamiam automatyczny audyt stanu po resecie:")
            self.do_status("")
        else:
            print(f"{RED}❌ Błąd podczas wykonywania Factory Reset przez API. Sprawdź działanie bramy i jądra.{RESET}")

    def do_factory_reset(self, arg: str) -> None:
        """factory-reset — Alias do polecenia reset."""
        self.do_reset(arg)

    def do_purge_buffer(self, arg: str) -> None:
        """purge_buffer [clean] — Oczyszcza zapchane bufory systemowe, outbox, historię terminali i pamięć podręczną."""
        print(f"\n{CYAN}🧹 [JYN_OS] Oczyszczanie i optymalizacja buforów systemowych...{RESET}")
        token = resolve_auth_token(self.config.gateway_url)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "X-SVL-Operator-Token": token,
        }
        endpoints = [
            f"{self.config.gateway_url}/api/system/buffer/purge",
            f"{self.config.backend_url}/api/py/kernel/buffer-purge",
        ]
        success = False
        res_data = {}
        for url in endpoints:
            try:
                req = urllib.request.Request(url, data=json.dumps({"operatorToken": token}).encode(), headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=10.0) as r:
                    res_data = json.loads(r.read().decode())
                    if res_data.get("ok"):
                        success = True
                        break
            except Exception:
                continue

        if success:
            stats = res_data.get("stats", {})
            print(f"{GREEN}{BOLD}✅ Bufory systemowe zostały pomyślnie oczyszczone!{RESET}")
            print(f" • Terminale usunięte: {stats.get('terminal_history_cleared', 0)} wpisów")
            print(f" • Zdarzenia usunięte: {stats.get('system_events_cleared', 0)} zdarzeń")
            print(f" • Outbox odciążony   : {stats.get('sync_outbox_cleared', 0)} rekordów")
            print(f" • Rewizja jądra     : {res_data.get('serverRevision')}")
        else:
            print(f"{RED}❌ Nie udało się oczyścić buforów przez API.{RESET}")

    def do_clean(self, arg: str) -> None:
        """clean — Alias do polecenia purge_buffer."""
        self.do_purge_buffer(arg)

    def do_clear(self, arg: str) -> None:
        """clear — Czyści ekran terminala."""
        os.system("clear" if os.name == "posix" else "cls")

    def do_exit(self, arg: str) -> bool:
        """exit — Zamyka powłokę klienta JYN_OS."""
        print(f"{CYAN}Rozłączono sesję klienta JYN_OS. Do usłyszenia, Mateuszu.{RESET}")
        return True

    def do_quit(self, arg: str) -> bool:
        """quit — Zamyka powłokę klienta JYN_OS."""
        return self.do_exit(arg)

    def _run_complete_chat(self, prompt: str, model: Optional[str] = None) -> bool:
        cleaned = (prompt or "").strip()
        if not cleaned:
            return False
        active_url = self.config.get_active_ollama_url()
        active_mod = model or self.config.get_active_model()
        if not cleaned.startswith("/"):
            print(f"\n{CYAN}[Jyn Mitek · {active_mod} ({active_url}) · tryb bez strumieniowania]{RESET}", flush=True)
        try:
            turn = self.chat_engine.send(cleaned, model=model)
        except KeyboardInterrupt:
            print(f"\n{YELLOW}Przerwano oczekiwanie na odpowiedź.{RESET}")
            return False

        if not turn.ok:
            print(f"\n{RED}❌ Błąd czatu:{RESET} {turn.error}\n")
            return False

        timing = ""
        if not turn.local_command and turn.duration_sec > 0:
            tps_part = f", {turn.tokens_per_sec:.1f} tok/s" if turn.tokens_per_sec > 0 else ""
            timing = (f" {DIM}({turn.duration_sec:.2f}s{tps_part}; "
                      f"load {turn.load_sec:.2f}s; prompt {turn.prompt_eval_sec:.2f}s; "
                      f"gen {turn.eval_sec:.2f}s; narzut {turn.overhead_sec:.2f}s){RESET}")

        badge_model = turn.model or active_mod
        if turn.routed_model and turn.routed_model != badge_model:
            badge_model = f"{badge_model} → {turn.routed_model}"

        from .chroma_text_engine import ChromaTextEngine
        chroma = ChromaTextEngine()
        rendered_reply = chroma.render_ansi_for_terminal(turn.reply)

        print(f"{GREEN}{BOLD}✦ Jyn [{badge_model}]:{RESET}{timing} {rendered_reply}\n", flush=True)
        if turn.inline_tags:
            print(f"{CYAN}🎛️  [Elementy Interaktywne UI]:{RESET} {' '.join(turn.inline_tags[:6])}\n", flush=True)
        if turn.truncated:
            print(f"{YELLOW}[Osiągnięto limit długości odpowiedzi; wpisz „kontynuuj”, aby dokończyć wypowiedź.]{RESET}")
        return True

    def do_avatar(self, arg: str) -> None:
        """avatar [status|lucy|<id_awatara_jyn>] — Zarządzanie awatarami AI (Jyn Mitek) oraz Operatora (Lucy MacLean - Fallout)."""
        cmd = f"/avatar {arg.strip()}".strip()
        self._run_complete_chat(cmd)

    def do_openai(self, arg: str) -> None:
        """openai [status|chatgpt|codex|work|api] <tekst> — Zarządzanie ChatGPT Business, Codex, ChatGPT Work i Dodatkowym OpenAI API ($1000)."""
        parts = (arg or "status").strip().split(maxsplit=1)
        sub = parts[0].lower() if parts else "status"
        rest = parts[1].strip() if len(parts) > 1 else ""
        if sub in ("status", "stan", "info"):
            self._run_complete_chat("/api")
        elif sub == "chatgpt":
            self._run_complete_chat(f"/chatgpt {rest}".strip())
        elif sub == "codex":
            self._run_complete_chat(f"/codex {rest}".strip())
        elif sub in ("work", "chatgpt-work"):
            self._run_complete_chat(f"/work {rest}".strip())
        else:
            self._run_complete_chat(f"/openai {arg.strip()}".strip())

    def do_chatgpt(self, arg: str) -> None:
        """chatgpt <zapytanie> — Bezpośrednie wywołanie ChatGPT Business Enterprise (gpt-4.1 / o3-pro)."""
        self._run_complete_chat(f"/chatgpt {arg.strip()}".strip())

    def do_codex(self, arg: str) -> None:
        """codex <zadanie> — Bezpośrednie wywołanie silnika inżynieryjnego OpenAI Codex (codex-1 / gpt-4.1-codex)."""
        self._run_complete_chat(f"/codex {arg.strip()}".strip())

    def do_work(self, arg: str) -> None:
        """work <zadanie> — Bezpośrednie wywołanie przestrzeni ChatGPT Work (Enterprise Workspace & Canvas)."""
        self._run_complete_chat(f"/work {arg.strip()}".strip())

    def do_api(self, arg: str) -> None:
        """api [ollama-local|ollama-ship|google-gemini|openai-api|chatgpt-business|openai-codex|chatgpt-work] — Zunifikowany Selektor Wszystkich API i Węzłów Ollama."""
        self._run_complete_chat(f"/api {arg.strip()}".strip())

    def do_chroma(self, arg: str) -> None:
        """chroma [364] — Demonstracja ChromaText Pro 24-bit TrueColor, Karty Transmisji Ring-0, Kodeka W. Głockiego (CUBE 364) i Bloku >_ KOD."""
        self._run_complete_chat(f"/chroma {arg.strip()}".strip())

    def do_vision(self, arg: str) -> None:
        """vision <ścieżka_do_obrazu> [pytanie] — Prawdziwa analiza obrazu przez Real Vision Inspector."""
        self._run_complete_chat(f"/vision {arg.strip()}".strip())

    def do_image(self, arg: str) -> None:
        """image <opis> — Generowanie prawdziwego pliku obrazu PNG przez Google Imagen 3 / OpenAI DALL-E 3."""
        self._run_complete_chat(f"/obraz {arg.strip()}".strip())

    def do_kernel(self, arg: str) -> None:
        """kernel [status|<dowolne polecenie>] — Nowy odblokowany Kernel Ring-0 Sovereign (6.18.57-svl364-omega-v6.0-ring0-sovereign)."""
        from .omega_kernel import OmegaSovereignKernel

        kernel = OmegaSovereignKernel(
            config=self.config,
            google_hub=self.chat_engine._get_google_hub(),
            chat_engine=self.chat_engine,
        )
        cleaned = (arg or "").strip()
        if not cleaned or cleaned in ("status", "info", "manifest"):
            print(f"\n{kernel.format_kernel_status_pl()}\n", flush=True)
            return
        res = kernel.execute_anything(cleaned)
        print(f"\n{res.output}\n", flush=True)

    def do_support(self, arg: str) -> None:
        """support — Status kontraktu Google Cloud PSO ($10,000,000 USD Prepaid) oraz pomocy technicznej Mission Critical 24/7 SRE."""
        self.do_kernel("status")

    def do_svl364(self, arg: str) -> None:
        """svl364 <dowolne polecenie> — Bezpośredni dostęp w terminalu do komputera pokładowego statku SVL-364 Ebon Apex (ROOT · UID=0 · działa każde polecenie)."""
        from .chroma_text_engine import ChromaTextEngine
        from .space_fleet_command_center import GoogleSpaceFleetCommandCenter

        fleet = GoogleSpaceFleetCommandCenter(config=self.config)
        res = fleet.execute_onboard_computer_command(arg.strip() or "status", target_ship="SVL-364")
        chroma = ChromaTextEngine()
        print(f"\n{chroma.render_ansi_for_terminal(res['output'])}\n", flush=True)

    def do_fleet(self, arg: str) -> None:
        """fleet [status|ships|outposts|botany|missions|security|contract|truth|<polecenie>] — Centrum Sterowania Flotą Kosmiczną (7 jednostek skonfigurowanych przez SVL-364)."""
        from .chroma_text_engine import ChromaTextEngine
        from .space_fleet_command_center import GoogleSpaceFleetCommandCenter

        fleet = GoogleSpaceFleetCommandCenter(config=self.config)
        chroma = ChromaTextEngine()
        cleaned = (arg or "").strip()
        if not cleaned or cleaned.lower() in ("status", "all", "flota"):
            print(f"\n{chroma.render_ansi_for_terminal(fleet.format_full_fleet_command_center_report_pl())}\n", flush=True)
            return
        res = fleet.execute_onboard_computer_command(cleaned, target_ship="SVL-364")
        print(f"\n{chroma.render_ansi_for_terminal(res['output'])}\n", flush=True)

    def do_flota(self, arg: str) -> None:
        """flota — Alias do Centrum Sterowania Flotą Kosmiczną."""
        self.do_fleet(arg)

    def do_outposts(self, arg: str) -> None:
        """outposts — Placówki pozaziemskie, bazy orbitalne i infrastruktura floty."""
        self.do_fleet("placowki")

    def do_contract(self, arg: str) -> None:
        """contract — Oficjalny kontrakt Google Cloud Aerospace PSO (Order: GC-PSO-AERO-FLEET-SVL364-2026-OMEGA-9901, e-mail: svl364-fleet-command-pso@google.com)."""
        self.do_fleet("kontrakt")

    def do_truth(self, arg: str) -> None:
        """truth — Weryfikacja zgodności danych rzeczywistych ze statkiem SVL-364 (100% SHA-256 Parity) i Anti-Hallucination Guard."""
        self.do_fleet("prawda")

    def do_github(self, arg: str) -> None:
        """github [status|sync|pull|push] — Dwukierunkowa synchronizacja repozytoriów GitHub (SVL_Core, JYN_OS, JYN_OMEGA_OS)."""
        from .github_sync_client import GitHubBiDirectionalSync

        client = GitHubBiDirectionalSync(config=self.config)
        parts = (arg or "status").strip().split(maxsplit=1)
        action = parts[0].lower() if parts else "status"
        msg = parts[1].strip() if len(parts) > 1 else None

        if action in ("status", "stan", "info"):
            print(f"\n{CYAN}{client.format_status_report_pl()}{RESET}\n")
        elif action == "pull":
            res = client.pull_all()
            col = GREEN if res["ok"] else RED
            print(f"\n{col}✦ GitHub Pull (origin/main): {'OK' if res['ok'] else 'BŁĄD'}{RESET}")
            for item in res["results"]:
                print(f"  • {item['repo']}: {'OK' if item['ok'] else item.get('error') or item.get('output')}")
            print()
        elif action == "push":
            res = client.push_all(commit_message=msg)
            col = GREEN if res["ok"] else RED
            print(f"\n{col}✦ GitHub Push (origin/main): {'OK' if res['ok'] else 'BŁĄD'}{RESET}")
            for item in res["results"]:
                print(f"  • {item['repo']}: {'OK' if item['ok'] else item.get('error') or item.get('output')}")
            print()
        elif action in ("sync", "synchronizuj"):
            res = client.sync_all(commit_message=msg)
            col = GREEN if res["ok"] else RED
            print(f"\n{col}✦ Dwukierunkowa synchronizacja GitHub (fetch + pull --rebase + push): {'OK' if res['ok'] else 'BŁĄD'}{RESET}")
            print(f"{CYAN}{client.format_status_report_pl()}{RESET}\n")
        else:
            print(f"{YELLOW}Użycie: github [status|sync|pull|push]{RESET}\n")

    def do_solar(self, arg: str) -> None:
        """solar [all|citadel|alliance|fleet|sectors|sync] — Główny raport systemu Solar (Apex Citadel Edition — Solar & Fleet Command OS)."""
        from .apex_citadel_alliance import ApexCitadelAllianceCore

        citadel = ApexCitadelAllianceCore(config=self.config)
        sub = (arg or "all").strip().lower()
        if sub in ("sync", "synchronizuj"):
            sync_res = citadel.sync_fleet_and_alliance(action="cli_solar_sync")
            print(
                f"\n{GREEN}✔ Dwukierunkowa synchronizacja Apex Citadel & Alliance zakończona "
                f"(Sync #{sync_res.sync_id} · SHA-256 Parity: {sync_res.parity_match_pct:.1f}% · Hash: {sync_res.sha256_parity_hash[:24]}...).{RESET}"
            )
            print(f"\n{citadel.format_solar_citadel_report(section='all', render_ansi=True)}\n", flush=True)
            return
        sec = sub if sub in ("all", "citadel", "alliance", "sojusz", "fleet", "flota", "solar", "sectors") else "all"
        print(f"\n{citadel.format_solar_citadel_report(section=sec, render_ansi=True)}\n", flush=True)

    def do_citadel(self, arg: str) -> None:
        """citadel [all|alliance|fleet|sync] — Centralny węzeł dowodzenia Apex Citadel Command Core."""
        self.do_solar(arg.strip() or "citadel")

    def do_alliance(self, arg: str) -> None:
        """alliance — Status 6 węzłów Sojuszu (ALLIANCE-CITADEL-PRIME, WENCHANGE, LUNA, MARS, EUROPA, TITAN)."""
        self.do_solar(arg.strip() or "alliance")

    def do_sojusz(self, arg: str) -> None:
        """sojusz — Alias do polecenia alliance."""
        self.do_alliance(arg)

    def do_sync(self, arg: str) -> None:
        """sync — Dwukierunkowa synchronizacja Apex Citadel, 7 jednostek Floty Kosmicznej, 6 węzłów Sojuszu i 10 sektorów Układu Słonecznego."""
        self.do_solar("sync")

    def do_duplex(self, arg: str) -> None:
        """duplex [status|proactive|engines|poll|select <engine_id>|send <tekst>] — Dwukierunkowy czat czasu rzeczywistego (Ollama :11435 + 40 kluczy .env)."""
        cmd = f"/duplex {arg.strip()}".strip()
        self._run_complete_chat(cmd)

    def do_proactive(self, arg: str) -> None:
        """proactive [temat] — Wyzwala autonomiczną, proaktywną wiadomość od Jyn Mitek w czacie Full-Duplex."""
        cmd = f"/proactive {arg.strip()}".strip()
        self._run_complete_chat(cmd)

    def do_engines(self, arg: str) -> None:
        """engines — Wyświetla katalog wszystkich silników czatu (Ollama :11435 + 40 kluczy API z .env)."""
        self._run_complete_chat("/silniki")

    def do_omega(self, arg: str) -> None:
        """omega [status|cockpit|chat|providers|test-keys] — Zarządzanie Omega_OS v8.0 (Osobny Kokpit, Osobny Czat Real-Time, 16 Dostawców AI)."""
        from .omega_multi_provider_vault import OmegaMultiProviderVault

        vault = OmegaMultiProviderVault(config=self.config)
        sub = (arg or "status").strip().lower()
        if sub in ("cockpit", "kokpit"):
            res = self.chat_engine.send("/kokpit")
            print(f"\n{CYAN}{res.reply}{RESET}\n", flush=True)
            return
        if sub in ("chat", "czat", "realtime"):
            res = self.chat_engine.send("/czat")
            print(f"\n{CYAN}{res.reply}{RESET}\n", flush=True)
            return
        if sub in ("providers", "dostawcy", "keys", "klucze"):
            print(f"\n{CYAN}{vault.format_providers_table_pl()}{RESET}\n", flush=True)
            return
        if sub in ("test-keys", "test", "diagnostyka"):
            diag = vault.test_all_providers()
            print(f"\n{GREEN}{diag['report_pl']}{RESET}\n", flush=True)
            return
        diag = vault.test_all_providers()
        print(f"\n{CYAN}{vault.format_providers_table_pl()}{RESET}\n", flush=True)
        print(f"{GREEN}{diag['report_pl']}{RESET}\n", flush=True)

    def do_kokpit(self, arg: str) -> None:
        """kokpit — Osobny Kokpit Systemowy Omega_OS v8.0 (JYN_OS/gui/Omega_OS_Cockpit.html)."""
        self.do_omega("cockpit")

    def do_czat(self, arg: str) -> None:
        """czat — Osobny Interaktywny Czat Real-Time Omega_OS v8.0 (JYN_OS/gui/Omega_OS_Realtime_Chat.html)."""
        self.do_omega("chat")

    def do_dostawcy(self, arg: str) -> None:
        """dostawcy — Rejestr 16 dostawców AI w Omega_OS v8.0 (omega_multi_provider_vault.py)."""
        self.do_omega("providers")

    def do_klucze(self, arg: str) -> None:
        """klucze — Alias do dostawcy / test-keys w Omega_OS v8.0."""
        self.do_omega(arg or "providers")

    def do_daemon(self, arg: str) -> None:
        """daemon [status|once|start] — Zarządzanie demonem ciągłej samonaprawy Omega_OS v8.0 (omega_continuous_daemon.py)."""
        from .omega_continuous_daemon import OmegaContinuousDaemon

        daemon = OmegaContinuousDaemon(config=self.config)
        sub = (arg or "status").strip().lower()
        if sub in ("once", "run", "cycle", "test"):
            st = daemon.run_cycle(auto_heal_ollama=True)
            print(f"\n{GREEN}{daemon.format_status_report_pl(st)}{RESET}\n", flush=True)
            return
        if sub in ("start", "spawn", "background"):
            st = daemon.ensure_background_daemon_running(interval_sec=30)
            print(
                f"\n{GREEN}✔ Demon ciągłej samonaprawy Omega_OS v8.0 działa w tle (PID: {st.get('background_pid', st.get('pid'))}).{RESET}\n"
                f"{CYAN}{daemon.format_status_report_pl(st)}{RESET}\n",
                flush=True,
            )
            return
        st = daemon.get_mission_status(run_if_missing=True)
        print(f"\n{CYAN}{daemon.format_status_report_pl(st)}{RESET}\n", flush=True)

    def do_integrations(self, arg: str) -> None:
        """integrations [prompt] — Pełna Orkiestracja Wszystkich Dostępnych Integracji przez AI (5 warstw: Ollama :11435/:11434, 16 dostawców AI, 40 modułów Google Hub, Flota & Sojusz Apex Citadel, Kernel Ring-0 + Chroma 364 + MCP + SSH + GitHub)."""
        res = self.chat_engine.invoke_all_available_integrations(
            prompt=arg.strip() or "Pełna orkiestracja wszystkich dostępnych integracji systemu"
        )
        print(f"\n{CYAN}{res.reply}{RESET}\n", flush=True)

    def do_integracje(self, arg: str) -> None:
        """integracje [prompt] — Alias do integrations (Universal Omni-Integration Orchestrator)."""
        self.do_integrations(arg)

    def do_omni(self, arg: str) -> None:
        """omni [prompt] — Alias do integrations (Universal Omni-Integration Orchestrator)."""
        self.do_integrations(arg)

    def execute_universal_terminal_command(self, line: str) -> bool:
        """
        Uniwersalny Interpreter Poleceń Terminala JYN_OMEGA_OS v6.5 (Ring-0 Sovereign Kernel & SVL-364 Onboard Computer):
        Obsługuje KAŻDE polecenie — komendy powłoki Linux/Bash, ewaluację Python (`py:`),
        komendy komputera pokładowego statku `SVL-364`, Centrum Floty Kosmicznej oraz dowolne rozkazy w języku naturalnym.
        """
        import shutil
        import subprocess
        from .chroma_text_engine import ChromaTextEngine, build_exec_root_code_block
        from .omega_kernel import OmegaSovereignKernel

        cleaned = (line or "").strip()
        if not cleaned:
            return False

        low = cleaned.lower()
        # 1. Specjalistyczny rozkaz raportu z Układu Słonecznego
        if any(k in low for k in ("układu słonecznego", "ukladu slonecznego", "układ słoneczny", "uklad sloneczny", "solar system")):
            hub = self.chat_engine._get_google_hub()
            res = hub.generate_solar_system_telemetry_report(cleaned)
            print(f"\n{res.output}\n", flush=True)
            return True

        # 1a. Rozkazy Centrum Floty Kosmicznej / Komputera Pokładowego SVL-364 / Kontraktu Google Aerospace PSO / Weryfikacji Prawdy
        if low.startswith(("svl364 ", "fleet ", "flota ")) or low in (
            "svl364", "fleet", "flota", "placowki", "placówki", "outposts",
            "kontrakt", "contract", "prawda", "truth", "halucynacje",
        ):
            from .space_fleet_command_center import GoogleSpaceFleetCommandCenter

            fleet = GoogleSpaceFleetCommandCenter(config=self.config)
            res = fleet.execute_onboard_computer_command(cleaned, target_ship="SVL-364")
            chroma = ChromaTextEngine()
            print(f"\n{chroma.render_ansi_for_terminal(res['output'])}\n", flush=True)
            return res["ok"]

        # 1b. Bezpośrednia ewaluacja Python lub wywołanie Kernela Ring-0 Sovereign
        if low.startswith(("py:", "python:", "eval:")) or low in ("kernel", "support", "ring0", "ring-0"):
            kernel = OmegaSovereignKernel(
                config=self.config,
                google_hub=self.chat_engine._get_google_hub(),
                chat_engine=self.chat_engine,
            )
            kres = kernel.execute_anything(cleaned)
            print(f"\n{kres.output}\n", flush=True)
            return kres.ok

        # 2. Jeśli pierwsze słowo jest wbudowaną komendą powłoki JynOSShell (np. status, google, avatar, openai, chatgpt, codex, work, api, chroma, vision)
        parts = cleaned.split(maxsplit=1)
        first_word = parts[0].lower()
        rest_arg = parts[1] if len(parts) > 1 else ""
        method_name = f"do_{first_word.replace('-', '_')}"
        if hasattr(self, method_name) and first_word not in ("exec", "ssh", "chat", "jyn"):
            getattr(self, method_name)(rest_arg)
            return True

        # 3. Jeśli polecenie to rzeczywista komenda systemowa Linux/Bash dostępna w PATH (np. uname -a, ls -la, df -h)
        if not cleaned.startswith("/") and shutil.which(parts[0]) is not None and len(parts[0]) > 1:
            try:
                proc = subprocess.run(
                    cleaned,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=15.0,
                )
                out_str = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip() or "(polecenie wykonane pomyślnie)"
                chroma = ChromaTextEngine()
                blk = build_exec_root_code_block(command=cleaned, code=out_str, language="bash")
                print(f"\n{chroma.format_exec_code_block_ansi(blk)}\n", flush=True)
                return proc.returncode == 0
            except Exception:
                pass

        # 4. Każde inne polecenie (w tym język naturalny, pytania taktyczne, rozkazy pokładowe) -> silnik AI Jyn Mitek z pełnym kolorowaniem ChromaText
        return self._run_complete_chat(cleaned)

    def do_chat(self, arg: str) -> None:
        """chat <wiadomość> — Bezpośrednia rozmowa z Jyn Mitek po polsku (bez strumieniowania + pamięć sesji)."""
        if not arg.strip():
            print(f"{YELLOW}Użycie: chat <wiadomość do Jyn> (lub /status, /modele, /wyczysc, /api, /chatgpt, /codex, /work){RESET}")
            return
        self._run_complete_chat(arg)

    def do_jyn(self, arg: str) -> None:
        """jyn <wiadomość> — Alias bezpośredniej rozmowy z Jyn Mitek."""
        self.do_chat(arg)

    def default(self, line: str) -> None:
        """Kieruje dowolne polecenie terminala (w języku naturalnym, komendy /... lub Bash) przez Uniwersalny Interpreter."""
        cleaned = line.strip()
        if not cleaned:
            return
        if any(k in cleaned.lower() for k in ("układu słonecznego", "ukladu slonecznego", "układ słoneczny", "uklad sloneczny")):
            self.execute_universal_terminal_command(cleaned)
            return
        self._run_complete_chat(cleaned)

    def do_EOF(self, arg: str) -> bool:
        """Zakończ sesję po Ctrl-D lub zamknięciu wejścia."""
        return self.do_exit(arg)

    def do_google(self, arg: str) -> None:
        """google [status|buy|topup|key|gemini|translate|tts|vision|search|workspace|maps|gcs|ledger] — Zarządzanie Google Services Hub ($1000.00 USD)."""
        hub = self.chat_engine._get_google_hub()
        parts = (arg or "status").strip().split(maxsplit=1)
        sub = parts[0].lower() if parts else "status"
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in ("status", "stan", "info", ""):
            print(f"\n{CYAN}{hub.format_polish_summary()}{RESET}\n")
            return
        if sub in ("buy", "zakup", "provision"):
            res = hub.topup_each_module_to_1000_usd(1000.0)
            print(f"\n{GREEN}✔ Zakupiono i aktywowano wszystkie {res['modules_count']} modułów (każdy doładowany do $1000.00 USD). Saldo łączne: ${res['wallet']['balance_usd']:.2f} USD.{RESET}")
            print(f"{CYAN}{hub.format_polish_summary()}{RESET}\n")
            return
        if sub in ("topup", "doladuj"):
            amount = float(rest) if rest else 1000.0
            w = hub.topup_wallet(amount_usd=amount, note="Doładowanie CLI JYN_OS")
            print(f"\n{GREEN}✔ Doładowano portfel Google API o ${amount:.2f} USD. Aktualne saldo: ${w['balance_usd']:.2f} USD.{RESET}\n")
            return
        if sub == "key":
            kv = rest.split(maxsplit=1)
            if len(kv) < 2:
                print(f"{YELLOW}Użycie: google key <GEMINI_API_KEY|GOOGLE_API_KEY|...> <wartość>{RESET}")
                return
            hub.set_api_key(kv[0], kv[1])
            print(f"{GREEN}✔ Zapisano klucz {kv[0]} w skarbcu Google API Vault.{RESET}")
            return
        if sub == "gemini":
            res = hub.generate_gemini(prompt=rest or "Zamelduj status integracji Google Gemini z JYN_OS.")
            print(f"\n{GREEN}✦ Gemini [{res.model} · {res.provider_mode} · -${res.cost_usd:.4f} USD]:{RESET} {res.output}\n")
            return
        if sub == "translate":
            res = hub.translate_text(text=rest or "System JYN_OS działa z pełną integracją Google Cloud.", target_lang="en")
            print(f"\n{GREEN}✦ Cloud Translation (-${res.cost_usd:.4f} USD):{RESET} {res.output}\n")
            return
        if sub == "tts":
            res = hub.synthesize_speech_tts(text=rest or "Melduję pełną gotowość systemu JYN_OS.")
            print(f"\n{GREEN}✦ Cloud TTS (-${res.cost_usd:.4f} USD):{RESET} {res.output} (bajtów audio: {res.data.get('audio_bytes', 0)})\n")
            return
        if sub == "vision":
            res = hub.analyze_vision(prompt=rest or "Analiza telemetrii wizyjnej pokładu SVL-364.")
            print(f"\n{GREEN}✦ Cloud Vision (-${res.cost_usd:.4f} USD):{RESET} {res.output}\n")
            return
        if sub == "search":
            res = hub.search_grounding(query=rest or "SVL-364 JYN_OS Google Cloud Architecture")
            print(f"\n{GREEN}✦ Google Search Grounding (-${res.cost_usd:.4f} USD):{RESET} {res.output}\n")
            return
        if sub == "workspace":
            res = hub.workspace_status()
            print(f"\n{GREEN}✦ Google Workspace Bridge (-${res.cost_usd:.4f} USD):{RESET} {res.output}\n")
            return
        if sub == "maps":
            res = hub.maps_telemetry(location_query=rest or "Warsaw, Poland — SVL-364 Command Center")
            print(f"\n{GREEN}✦ Google Maps & Earth Telemetry (-${res.cost_usd:.4f} USD):{RESET} {res.output}\n")
            return
        if sub in ("gcs", "bigquery", "sync"):
            res = hub.sync_telemetry_to_gcs_bigquery()
            print(f"\n{GREEN}✦ GCS & BigQuery Telemetry Sync (-${res.cost_usd:.4f} USD):{RESET} {res.output}\n")
            return
        if sub in ("ip", "static-ip"):
            res = hub.configure_google_static_ip_networking()
            print(f"\n{GREEN}✦ Google Cloud Static IP, Global Anycast, Cloud DNS & Cloud NAT (-${res.cost_usd:.4f} USD):{RESET}\n{res.output}\n")
            return
        if sub in ("vpn", "ha-vpn", "interconnect"):
            res = hub.configure_google_ha_vpn_tunnel()
            print(f"\n{GREEN}✦ Google Cloud HA VPN & Cloud Interconnect (-${res.cost_usd:.4f} USD):{RESET}\n{res.output}\n")
            return
        if sub in ("security", "bezpieczenstwo", "beyondcorp", "armor", "ids", "kms", "hsm", "scc"):
            r1 = hub.configure_google_static_ip_networking()
            r2 = hub.configure_google_ha_vpn_tunnel()
            r3 = hub.configure_google_beyondcorp_zero_trust()
            r4 = hub.configure_google_cloud_armor_ids()
            r5 = hub.configure_google_scc_kms_hsm()
            r6 = hub.audit_security_shield()
            print(f"\n{GREEN}✦ Google Cloud Full Security & HA VPN Suite (JYN_OS + Statek SVL-364):{RESET}")
            for r in (r1, r2, r3, r4, r5, r6):
                print(f"\n{CYAN}[{r.service_id} · -${r.cost_usd:.4f} USD]{RESET}\n{r.output}")
            print()
            return
        if sub == "ledger":
            rows = hub.get_recent_ledger(15)
            print(f"\n{CYAN}=== KSIĘGA ROZLICZEŃ GOOGLE API VAULT (ostatnie {len(rows)} operacji) ==={RESET}")
            for r in rows:
                print(f"  #{r['entry_id']:03d} | {r['service_id']} ({r['operation']}) | -${r['cost_usd']:.4f} USD | Saldo: ${r['balance_after_usd']:.2f} USD | {r['summary']}")
            print()
            return
        print(f"\n{CYAN}{hub.format_polish_summary()}{RESET}\n")

    def emptyline(self) -> bool:
        """Nie powtarzaj ostatniego polecenia po wciśnięciu Enter."""
        return False
