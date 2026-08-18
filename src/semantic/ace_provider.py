import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .semantic_types import LexicalContext, SemanticAnalysis


class SemanticSearchSpaceGenerator:
    """
    Semantic search-space generator.

    - Preferred mode: use ACE + PyDelphin analyses (derivation/MRS).
    - Stage-1 fallback: deterministic pseudo analyses for PP attachment.
    """

    def __init__(
        self,
        ace_bin: Optional[str] = None,
        erg_dat: Optional[str] = None,
        max_analyses: int = 32,
        interact_timeout_sec: Optional[int] = None,
    ):
        self.ace_bin = ace_bin or os.environ.get("ACE_BIN") or self._discover_ace_bin()
        self.erg_dat = erg_dat or os.environ.get("ERG_DAT") or self._discover_erg_dat()
        self.max_analyses = max_analyses
        self.interact_timeout_sec = self._resolve_interact_timeout(interact_timeout_sec)
        self._cache: Dict[Tuple[str, str], List[SemanticAnalysis]] = {}
        self._pydelphin_error: Optional[Exception] = None
        self._has_pydelphin = False
        self._ace_runtime_error: str = ""
        self._ace_probe_ok: Optional[bool] = None
        self._ace_parser: Any = None
        try:
            # Imported lazily and optionally; training code should still run without it.
            from delphin import ace as _ace  # type: ignore

            self._ace_mod = _ace
            self._has_pydelphin = True
        except Exception as exc:  # pragma: no cover - environment dependent
            self._ace_mod = None
            self._pydelphin_error = exc

    @property
    def ace_enabled(self) -> bool:
        return bool(self._has_pydelphin and self.ace_bin and self.erg_dat and self._ace_binary_runnable())

    def status(self) -> Dict[str, Any]:
        return {
            "ace_enabled": self.ace_enabled,
            "has_pydelphin": self._has_pydelphin,
            "ace_bin": self.ace_bin or "",
            "erg_dat": self.erg_dat or "",
            "interact_timeout_sec": self.interact_timeout_sec,
            "pydelphin_error": str(self._pydelphin_error) if self._pydelphin_error else "",
            "ace_runtime_error": self._ace_runtime_error,
        }

    @staticmethod
    def _resolve_interact_timeout(explicit: Optional[int]) -> int:
        if explicit is not None:
            return max(1, int(explicit))
        raw = os.environ.get("ACE_INTERACT_TIMEOUT_SEC") or os.environ.get("ACE_TIMEOUT_SEC")
        if not raw:
            return 20
        try:
            return max(1, int(raw))
        except Exception:
            return 20

    @staticmethod
    def _discover_ace_bin() -> str:
        candidates: List[Path] = []
        if sys.platform.startswith("win"):
            # Prefer WSL proxy on Windows so PyDelphin can talk to Linux ACE.
            candidates.append(Path("tools/ace/ace_wsl.cmd"))
        candidates.extend(
            [
                Path("tools/ace/ace-0.9.34/ace"),
                Path("tools/ace/ace-0.9.34/ace.exe"),
            ]
        )
        for p in candidates:
            if p.exists():
                return str(p.resolve())
        return ""

    @staticmethod
    def _discover_erg_dat() -> str:
        candidates = [
            Path("tools/erg/erg-1214-x86-64-0.9.34.dat"),
            Path("tools/erg/erg.dat"),
        ]
        for p in candidates:
            if p.exists():
                return str(p.resolve())
        # fallback: first .dat in tools/erg
        d = Path("tools/erg")
        if d.exists():
            for p in d.glob("*.dat"):
                return str(p.resolve())
        return ""

    def _ace_binary_runnable(self) -> bool:
        if self._ace_probe_ok is not None:
            return self._ace_probe_ok
        if not self.ace_bin:
            self._ace_probe_ok = False
            return False
        if self._ace_runtime_error:
            self._ace_probe_ok = False
            return False
        ace_path = Path(self.ace_bin)
        if not ace_path.exists():
            self._ace_runtime_error = "ACE binary path does not exist."
            self._ace_probe_ok = False
            return False
        try:
            # Fast runtime probe.
            probe = subprocess.run(
                [self.ace_bin, "-V"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
                timeout=20,
            )
            if probe.returncode != 0:
                err = (probe.stderr or b"").decode("utf-8", errors="ignore").strip()
                self._ace_runtime_error = f"ACE probe returned code {probe.returncode}. {err}"
                self._ace_probe_ok = False
                return False
            self._ace_probe_ok = True
            return True
        except Exception as exc:
            self._ace_runtime_error = str(exc)
            # Common Windows case: Linux ELF binary cannot run natively.
            if sys.platform.startswith("win") and self.ace_bin.lower().endswith("\\ace"):
                self._ace_runtime_error = (
                    "ACE binary appears to be Linux ELF and is not runnable on Windows without WSL/Linux runtime."
                )
            self._ace_probe_ok = False
            return False

    def enumerate_analyses(self, ctx: LexicalContext) -> List[SemanticAnalysis]:
        cache_key = (ctx.sentence_id, ctx.surface)
        if cache_key in self._cache:
            return list(self._cache[cache_key])

        if self.ace_enabled:
            analyses = self._enumerate_with_ace(ctx)
            if analyses:
                self._cache[cache_key] = list(analyses)
                return analyses
        fallback = self._enumerate_stage1_fallback(ctx)
        self._cache[cache_key] = list(fallback)
        return fallback

    def _enumerate_with_ace(self, ctx: LexicalContext) -> List[SemanticAnalysis]:
        """
        Parse sentence with ACE and convert each result to a generic analysis object.
        """
        if self._ace_mod is None:
            return []
        sent = ctx.surface
        out: List[SemanticAnalysis] = []
        try:
            parser = self._get_ace_parser()
            if parser is None:
                return []
            response = self._interact_with_timeout(parser, sent)
            for i, result in enumerate(self._iter_results(response)):
                if i >= self.max_analyses:
                    break
                payload = self._result_payload(result)
                metadata = {
                    "source": "ace",
                    "score": payload.get("score"),
                    "tree": payload.get("tree", {}),
                    "dmrs": payload.get("dmrs", {}),
                    "raw": payload.get("raw", {}),
                }
                out.append(
                    SemanticAnalysis(
                        analysis_id=f"ace_{ctx.sentence_id}_{i}",
                        derivation=payload.get("derivation", {}),
                        mrs=payload.get("mrs", {}),
                        metadata=metadata,
                    )
                )
        except Exception as exc:
            self._ace_runtime_error = str(exc)
            self._close_ace_parser()
            return []
        return out

    def _get_ace_parser(self) -> Any:
        if self._ace_parser is not None:
            return self._ace_parser
        if self._ace_mod is None:
            return None
        try:
            # PyDelphin signature: ACEParser(grm, cmdargs=None, executable=None, ...)
            cmdargs: List[str] = []
            if self.interact_timeout_sec > 0:
                cmdargs = ["--timeout", str(self.interact_timeout_sec)]
            self._ace_parser = self._ace_mod.ACEParser(
                self.erg_dat,
                cmdargs=cmdargs,
                executable=self.ace_bin,
                stderr=subprocess.DEVNULL,
            )
            return self._ace_parser
        except Exception as exc:
            self._ace_runtime_error = str(exc)
            self._ace_parser = None
            return None

    def _interact_with_timeout(self, parser: Any, sent: str) -> Any:
        timeout = self.interact_timeout_sec
        if timeout <= 0:
            return parser.interact(sent)

        if not hasattr(signal, "SIGALRM"):
            return parser.interact(sent)
        if threading.current_thread() is not threading.main_thread():
            return parser.interact(sent)

        def _alarm_handler(signum: int, frame: Any) -> None:
            raise TimeoutError(f"ACE interact() exceeded {timeout}s")

        prev_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, float(timeout))
        try:
            return parser.interact(sent)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, prev_handler)

    def _close_ace_parser(self) -> None:
        if self._ace_parser is None:
            return
        try:
            self._ace_parser.close()
        except Exception:
            pass
        self._ace_parser = None

    @staticmethod
    def _iter_results(response: Any):
        # PyDelphin response usually has `.results()`; keep compatibility with dict-like outputs.
        if response is None:
            return []
        if hasattr(response, "results"):
            try:
                return response.results()
            except Exception:
                pass
        if isinstance(response, dict):
            if "results" in response and isinstance(response["results"], list):
                return response["results"]
        if isinstance(response, list):
            return response
        return []

    @staticmethod
    def _safe_call(obj: Any, fn_name: str) -> Any:
        if hasattr(obj, fn_name):
            fn = getattr(obj, fn_name)
            if callable(fn):
                try:
                    return fn()
                except Exception:
                    return None
        return None

    @staticmethod
    def _as_dict(value: Any) -> Dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        to_dict = getattr(value, "to_dict", None)
        if callable(to_dict):
            try:
                obj = to_dict()
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
        as_dict = getattr(value, "as_dict", None)
        if callable(as_dict):
            try:
                obj = as_dict()
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
        return {"value": str(value)}

    def _result_payload(self, result: Any) -> Dict[str, Any]:
        data: Dict[str, Any] = {}
        if isinstance(result, dict):
            data = result.get("result", result)
        elif hasattr(result, "get"):
            try:
                maybe = result.get("result", result)
                if isinstance(maybe, dict):
                    data = maybe
            except Exception:
                data = {}

        deriv = self._safe_call(result, "derivation")
        mrs = self._safe_call(result, "mrs")
        tree = self._safe_call(result, "tree")
        dmrs = self._safe_call(result, "dmrs")
        score = data.get("score") if isinstance(data, dict) else None
        if score is None:
            score = getattr(result, "score", None)

        if deriv is None and isinstance(data, dict):
            deriv = data.get("derivation")
        if mrs is None and isinstance(data, dict):
            mrs = data.get("mrs", data.get("MRS"))
        if tree is None and isinstance(data, dict):
            tree = data.get("tree")
        if dmrs is None and isinstance(data, dict):
            dmrs = data.get("dmrs")

        return {
            "derivation": self._as_dict(deriv),
            "mrs": self._as_dict(mrs),
            "tree": self._as_dict(tree),
            "dmrs": self._as_dict(dmrs),
            "score": score,
            "raw": data if isinstance(data, dict) else {"value": str(result)},
        }

    def _enumerate_stage1_fallback(self, ctx: LexicalContext) -> List[SemanticAnalysis]:
        """
        Stage-1 fallback when ACE/PyDelphin is unavailable.
        Produces two admissible interpretations for PP attachment.
        """
        shared_mrs = {
            "predications": [
                {"pred": "_v_rel", "lemma": ctx.verb_lex},
                {"pred": "_n_rel", "lemma": ctx.noun_lex},
                {"pred": "_p_rel", "lemma": ctx.prep_lex},
                {"pred": "_n_rel", "lemma": ctx.prep_obj_lex},
            ]
        }
        return [
            SemanticAnalysis(
                analysis_id=f"fallback_{ctx.sentence_id}_event",
                derivation={
                    "rule": "pp_attach_to_event",
                    "children": [
                        {"rule": "vp_head", "lex": ctx.verb_lex},
                        {"rule": "pp", "lex": f"{ctx.prep_lex} {ctx.prep_obj_lex}"},
                    ],
                },
                mrs=shared_mrs,
                metadata={"source": "fallback", "attach_head": "V"},
            ),
            SemanticAnalysis(
                analysis_id=f"fallback_{ctx.sentence_id}_entity",
                derivation={
                    "rule": "pp_attach_to_entity",
                    "children": [
                        {"rule": "np_head", "lex": ctx.noun_lex},
                        {"rule": "pp", "lex": f"{ctx.prep_lex} {ctx.prep_obj_lex}"},
                    ],
                },
                mrs=shared_mrs,
                metadata={"source": "fallback", "attach_head": "N1"},
            ),
        ]

    def __del__(self):
        # Best-effort cleanup for long local runs.
        self._close_ace_parser()
