"""Structured argument extraction and Pydantic validation for assistant tools.

Extracts, disambiguates, and validates parameters for the 7 deterministic tools.
Independent of CycloneLM.
"""

from collections import OrderedDict
from dataclasses import dataclass, field
import logging
import re
import threading
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple
from pydantic import BaseModel, ValidationError

from src.assistant.decision_support import DecisionSupportService
from src.assistant.tools.archetypes import ExplainVulnerabilityArchetypeInput
from src.assistant.tools.community import (
    AnalyzeInfrastructureAndExposureInput,
    DISTRICT_CANONICAL,
    LookupCommunityInput,
    VALID_DISTRICTS,
)
from src.assistant.tools.decision import (
    ExplainPreparednessAssessmentInput,
    GetInterventionRecommendationsInput,
)
from src.assistant.tools.regional import (
    CompareDistrictsInput,
    FilterAndRankCommunitiesInput,
    VALID_PRIORITY_BANDS,
)

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    """Standardized output from argument extraction."""

    parameters: Dict[str, Any] = field(default_factory=dict)
    is_valid: bool = False
    is_ambiguous: bool = False
    ambiguous_candidates: List[Dict[str, Any]] = field(default_factory=list)
    missing_required: List[str] = field(default_factory=list)
    validation_error: Optional[str] = None
    pydantic_instance: Optional[BaseModel] = None


@dataclass(frozen=True)
class _ImmutableGazetteerIndex:
    """Thread-safe, read-only gazetteer lookup tables shared across concurrent extractors."""

    village_index: Mapping[str, Tuple[Mapping[str, Any], ...]]
    pc11_index: Mapping[str, Mapping[str, Any]]
    shrid_index: Mapping[str, Mapping[str, Any]]
    sorted_villages: Tuple[str, ...]
    village_pattern: Optional[re.Pattern[str]]


_GAZETTEER_CACHE_LOCK = threading.Lock()
_GAZETTEER_CACHE: "OrderedDict[Tuple[Any, ...], _ImmutableGazetteerIndex]" = OrderedDict()
_GAZETTEER_CACHE_MAX_ENTRIES = 4


def _build_gazetteer_index(df: Any) -> _ImmutableGazetteerIndex:
    """Build immutable village, PC11, and SHRID lookup indexes once per distinct dataset."""
    raw_village_index: Dict[str, List[Mapping[str, Any]]] = {}
    raw_pc11_index: Dict[str, Mapping[str, Any]] = {}
    raw_shrid_index: Dict[str, Mapping[str, Any]] = {}

    def _add_alias(alias: str, entry: Mapping[str, Any]) -> None:
        clean = alias.strip().lower()
        if not clean:
            return
        bucket = raw_village_index.setdefault(clean, [])
        if not any(c["pc11_id"] == entry["pc11_id"] for c in bucket):
            bucket.append(entry)

    # Vectorized column iteration avoids per-row pandas Series overhead in df.iterrows()
    v_col = df["village_name"].tolist() if "village_name" in df.columns else [""] * len(df)
    p_col = df["pc11_id"].tolist() if "pc11_id" in df.columns else [""] * len(df)
    s_col = df["shrid2"].tolist() if "shrid2" in df.columns else [""] * len(df)
    d_col = df["district_name"].tolist() if "district_name" in df.columns else [""] * len(df)
    sd_col = df["subdistrict_name"].tolist() if "subdistrict_name" in df.columns else [""] * len(df)

    for raw_v, raw_p, raw_s, raw_d, raw_sd in zip(v_col, p_col, s_col, d_col, sd_col):
        raw_vname = "" if raw_v is None else str(raw_v).strip()
        pc11 = "" if raw_p is None else str(raw_p).strip()
        shrid = "" if raw_s is None else str(raw_s).strip()
        dist = "" if raw_d is None else str(raw_d).strip()
        subdist = "" if raw_sd is None else str(raw_sd).strip()

        entry: Mapping[str, Any] = MappingProxyType(
            {
                "village_name": raw_vname,
                "pc11_id": pc11,
                "shrid2": shrid,
                "district_name": dist,
                "subdistrict_name": subdist,
            }
        )

        if raw_vname:
            _add_alias(raw_vname, entry)
            base_name = re.sub(r"\s*\([^)]*\)", "", raw_vname).strip()
            if base_name and base_name.lower() != raw_vname.lower():
                _add_alias(base_name, entry)

            clean_base = base_name.lower()
            if clean_base.endswith("a") and len(clean_base) > 3:
                _add_alias(clean_base[:-1], entry)
            elif not clean_base.endswith("a"):
                _add_alias(clean_base + "a", entry)

        if pc11:
            raw_pc11_index[pc11] = entry
        if shrid:
            raw_shrid_index[shrid] = entry

    frozen_villages = MappingProxyType({k: tuple(v) for k, v in raw_village_index.items()})
    sorted_villages = tuple(sorted(frozen_villages.keys(), key=len, reverse=True))
    village_pattern = (
        re.compile(r"(?<!\w)(?:" + "|".join(re.escape(v) for v in sorted_villages) + r")(?!\w)")
        if sorted_villages
        else None
    )

    return _ImmutableGazetteerIndex(
        village_index=frozen_villages,
        pc11_index=MappingProxyType(raw_pc11_index),
        shrid_index=MappingProxyType(raw_shrid_index),
        sorted_villages=sorted_villages,
        village_pattern=village_pattern,
    )


class ArgumentExtractor:
    """Extracts, disambiguates, and validates parameters for the 7 deterministic tools."""

    TOOL_SCHEMA_MAP = {
        "lookup_community": LookupCommunityInput,
        "analyze_infrastructure_and_exposure": AnalyzeInfrastructureAndExposureInput,
        "explain_preparedness_assessment": ExplainPreparednessAssessmentInput,
        "get_intervention_recommendations": GetInterventionRecommendationsInput,
        "compare_districts": CompareDistrictsInput,
        "filter_and_rank_communities": FilterAndRankCommunitiesInput,
        "explain_vulnerability_archetype": ExplainVulnerabilityArchetypeInput,
    }

    PRIORITY_BAND_SYNONYMS = {
        "band 1": "BAND_1_CRITICAL",
        "band 1 critical": "BAND_1_CRITICAL",
        "critical": "BAND_1_CRITICAL",
        "band 2": "BAND_2_SPECIALIZED",
        "band 2 specialized": "BAND_2_SPECIALIZED",
        "specialized": "BAND_2_SPECIALIZED",
        "band 3": "BAND_3_MODERATE",
        "band 3 moderate": "BAND_3_MODERATE",
        "moderate": "BAND_3_MODERATE",
        "band 4": "BAND_4_ADEQUATE",
        "band 4 adequate": "BAND_4_ADEQUATE",
        "adequate": "BAND_4_ADEQUATE",
    }

    ARCHETYPE_SYNONYMS = {
        "cluster 0": 0,
        "archetype 0": 0,
        "urban corridor": 0,
        "cluster 1": 1,
        "archetype 1": 1,
        "foothill": 1,
        "cluster 2": 2,
        "archetype 2": 2,
        "rural interior": 2,
        "cluster 3": 3,
        "archetype 3": 3,
        "coastal belt": 3,
    }

    def __init__(self, service: Optional[DecisionSupportService] = None) -> None:
        self.service = service or DecisionSupportService()
        self._init_gazetteer()

    def _init_gazetteer(self) -> None:
        """Bind immutable, thread-safe gazetteer indexes (cached across extractors for identical datasets)."""
        df = self.service.ranked_df
        first_id = str(df["pc11_id"].iloc[0]) if len(df) > 0 and "pc11_id" in df.columns else ""
        last_id = str(df["pc11_id"].iloc[-1]) if len(df) > 0 and "pc11_id" in df.columns else ""
        cache_key = (
            str(getattr(self.service, "unified_data_path", "")),
            len(df),
            tuple(df.columns),
            first_id,
            last_id,
        )

        with _GAZETTEER_CACHE_LOCK:
            cached = _GAZETTEER_CACHE.get(cache_key)
            if cached is not None:
                _GAZETTEER_CACHE.move_to_end(cache_key)
                self._gazetteer = cached
            else:
                built = _build_gazetteer_index(df)
                _GAZETTEER_CACHE[cache_key] = built
                if len(_GAZETTEER_CACHE) > _GAZETTEER_CACHE_MAX_ENTRIES:
                    _GAZETTEER_CACHE.popitem(last=False)
                self._gazetteer = built

        self.village_index = self._gazetteer.village_index
        self.pc11_index = self._gazetteer.pc11_index
        self.shrid_index = self._gazetteer.shrid_index

    def extract_arguments(self, intent: str, text: str) -> ExtractionResult:
        """Extract arguments for the identified intent and validate via Pydantic."""
        if intent not in self.TOOL_SCHEMA_MAP:
            return ExtractionResult(is_valid=False, validation_error=f"Unsupported tool intent: {intent}")

        schema_cls = self.TOOL_SCHEMA_MAP[intent]

        if intent in ("analyze_infrastructure_and_exposure", "explain_preparedness_assessment", "get_intervention_recommendations"):
            return self._extract_single_identifier(schema_cls, text)
        elif intent == "lookup_community":
            return self._extract_lookup(schema_cls, text)
        elif intent == "compare_districts":
            return self._extract_compare_districts(schema_cls, text)
        elif intent == "filter_and_rank_communities":
            return self._extract_filter_rank(schema_cls, text)
        elif intent == "explain_vulnerability_archetype":
            return self._extract_archetype(schema_cls, text)

        return ExtractionResult(is_valid=False, validation_error="Unknown intent handler.")

    def _extract_district(self, text: str) -> Optional[str]:
        lower = text.lower()
        if "dakshina kannada" in lower or "dakshina" in lower:
            return "Dakshina Kannada"
        if "uttara kannada" in lower or "uttara" in lower:
            return "Uttara Kannada"
        if "udupi" in lower:
            return "Udupi"
        return None

    def _extract_all_districts(self, text: str) -> List[str]:
        lower = text.lower()
        found = []
        if "dakshina kannada" in lower or "dakshina" in lower:
            found.append("Dakshina Kannada")
        if "udupi" in lower:
            found.append("Udupi")
        if "uttara kannada" in lower or "uttara" in lower:
            found.append("Uttara Kannada")
        return found

    def _find_community_in_text(self, text: str, filter_district: Optional[str] = None) -> Tuple[Optional[str], bool, List[Dict[str, Any]]]:
        """Search text for matching SHRIDs, Census PC11 IDs, or village names with ambiguity detection."""
        # 1. Check for exact full SHRID identifier
        shrid_match = re.search(r"\b(\d{2}-\d{2}-\d{3}-\d{5}-\d{6})\b", text)
        if shrid_match:
            shrid_code = shrid_match.group(1)
            if shrid_code in self.shrid_index:
                return shrid_code, False, [self.shrid_index[shrid_code]]

        # 2. Check for valid Census PC11 ID (6-digit token present in pc11_index)
        # Exclude comma-grouped quantities (100,000), decimals (12.345678), dates (2026-11-28), and metric/money contexts.
        non_id_prefix_re = re.compile(
            r"(?:\brs\.?|\binr|\brupees|\bbudget|\bcost|\bpopulation|\bresidents|\bhouseholds|\bpeople|\bdate|\byear|\bphone|\btel|\bmobile|\bpincode|\bpin\s*code|\bpostal|\bzip)\s*(?:of|is|:|=)?\s*$"
        )
        explicit_id_cue_re = re.compile(r"\b(?:pc11|pc-11|pc\s*11|shrid|census)\b")
        for m in re.finditer(r"(?<![\d,./-])(\d{6})(?![\d,/]|-\d|\.\d)", text):
            code = m.group(1)
            if code not in self.pc11_index:
                continue
            pre_ctx = text[max(0, m.start() - 28):m.start()].lower()
            if non_id_prefix_re.search(pre_ctx) and not explicit_id_cue_re.search(pre_ctx):
                continue
            # Return canonical PC11 code so downstream resolution stays unique even for shared village names
            return code, False, [self.pc11_index[code]]

        # 3. Single-pass precompiled village pattern lookup (prefers longest match deterministically)
        village_pattern = getattr(self._gazetteer, "village_pattern", None)
        if village_pattern is None:
            return None, False, []

        lower_text = text.lower()
        district_regional_cues = (
            "district",
            "compare",
            "comparison",
            "versus",
            " vs ",
            "difference",
            "in udupi",
            "from udupi",
            "across udupi",
            "of udupi",
            "band ",
            "top ",
            "rank",
            "filter",
            "villages",
            "communities",
        )
        is_udupi_district_ctx = any(cue in lower_text for cue in district_regional_cues) and not any(
            t_cue in lower_text for t_cue in ("cmc", "municipality", "udupi town", "udupi city")
        )

        best_alias: Optional[str] = None
        for vm in village_pattern.finditer(lower_text):
            vname = vm.group(0)
            if vname == "udupi" and is_udupi_district_ctx:
                continue
            if best_alias is None or len(vname) > len(best_alias):
                best_alias = vname

        if best_alias is not None:
            candidates = [dict(c) for c in self.village_index[best_alias]]
            if filter_district:
                filtered = [c for c in candidates if c["district_name"].lower() == filter_district.lower()]
                if filtered:
                    candidates = filtered

            if len(candidates) > 1:
                subdist_hits = [
                    c
                    for c in candidates
                    if c.get("subdistrict_name") and c["subdistrict_name"].lower() in lower_text
                ]
                if subdist_hits:
                    candidates = subdist_hits

            if len(candidates) > 1:
                return candidates[0]["village_name"], True, candidates
            return candidates[0]["village_name"], False, candidates

        return None, False, []

    def _extract_single_identifier(self, schema_cls: Any, text: str) -> ExtractionResult:
        district_hint = self._extract_district(text)
        comm_name, is_ambig, candidates = self._find_community_in_text(text, filter_district=district_hint)

        if not comm_name:
            return ExtractionResult(
                parameters={},
                is_valid=False,
                missing_required=["identifier"],
                validation_error="Missing required community identifier (village name or Census PC11 ID).",
            )

        if is_ambig and not district_hint:
            return ExtractionResult(
                parameters={"identifier": comm_name},
                is_valid=False,
                is_ambiguous=True,
                ambiguous_candidates=candidates,
                validation_error=(
                    f"Ambiguous community '{comm_name}' matches multiple revenue units across districts: "
                    + ", ".join(f"{c['village_name']} in {c['district_name']} ({c['subdistrict_name']})" for c in candidates)
                    + ". Please specify the district or Census PC11 ID."
                ),
            )

        raw_params = {"identifier": comm_name}
        try:
            instance = schema_cls(**raw_params)
            return ExtractionResult(
                parameters=instance.model_dump(),
                is_valid=True,
                is_ambiguous=False,
                ambiguous_candidates=candidates,
                pydantic_instance=instance,
            )
        except ValidationError as e:
            return ExtractionResult(
                parameters=raw_params,
                is_valid=False,
                validation_error=str(e),
            )

    def _extract_lookup(self, schema_cls: Any, text: str) -> ExtractionResult:
        district_hint = self._extract_district(text)
        comm_name, is_ambig, candidates = self._find_community_in_text(text, filter_district=district_hint)

        query_str = comm_name if comm_name else text.strip()
        raw_params: Dict[str, Any] = {"query": query_str}
        if district_hint:
            raw_params["district"] = district_hint

        try:
            instance = schema_cls(**raw_params)
            return ExtractionResult(
                parameters=instance.model_dump(),
                is_valid=True,
                is_ambiguous=is_ambig and (district_hint is None),
                ambiguous_candidates=candidates if is_ambig else [],
                pydantic_instance=instance,
            )
        except ValidationError as e:
            return ExtractionResult(
                parameters=raw_params,
                is_valid=False,
                validation_error=str(e),
            )

    def _extract_compare_districts(self, schema_cls: Any, text: str) -> ExtractionResult:
        districts = self._extract_all_districts(text)
        if len(districts) < 2:
            return ExtractionResult(
                parameters={"districts_found": districts},
                is_valid=False,
                missing_required=["district_a", "district_b"] if not districts else ["district_b"],
                validation_error="Comparison requires two coastal districts ('Dakshina Kannada', 'Udupi', or 'Uttara Kannada').",
            )

        raw_params = {"district_a": districts[0], "district_b": districts[1]}
        try:
            instance = schema_cls(**raw_params)
            return ExtractionResult(
                parameters=instance.model_dump(),
                is_valid=True,
                pydantic_instance=instance,
            )
        except ValidationError as e:
            return ExtractionResult(parameters=raw_params, is_valid=False, validation_error=str(e))

    def _extract_filter_rank(self, schema_cls: Any, text: str) -> ExtractionResult:
        lower = text.lower()
        raw_params: Dict[str, Any] = {}

        # 1. District
        dist = self._extract_district(text)
        if dist:
            raw_params["district"] = dist

        # 2. Priority Band
        for syn, band in self.PRIORITY_BAND_SYNONYMS.items():
            if syn in lower:
                raw_params["priority_band"] = band
                break
        if "priority_band" not in raw_params:
            explicit_band = re.search(r"\b(?:priority[\s_]*)?band\s+(-?\d+)\b", lower)
            if explicit_band:
                raw_params["priority_band"] = int(explicit_band.group(1))

        # 3. Limit (e.g. "top 5", "top 10")
        limit_match = re.search(r"\btop\s+(\d+)\b", lower)
        if limit_match:
            raw_params["limit"] = min(20, max(1, int(limit_match.group(1))))

        # 4. Sort by coastal distance
        if any(w in lower for w in ["proximity to coast", "coastal distance", "closest to coast"]):
            raw_params["sort_by"] = "dist_coast_km"
            raw_params["ascending"] = True

        try:
            instance = schema_cls(**raw_params)
            return ExtractionResult(
                parameters=instance.model_dump(),
                is_valid=True,
                pydantic_instance=instance,
            )
        except ValidationError as e:
            return ExtractionResult(parameters=raw_params, is_valid=False, validation_error=str(e))

    def _extract_archetype(self, schema_cls: Any, text: str) -> ExtractionResult:
        import re

        lower = text.lower()
        raw_params: Dict[str, Any] = {}

        # 1. Explicit numeric archetype / cluster ID check (catch out-of-range values such as 99)
        num_matches = re.findall(
            r"\b(?:archetype|cluster)(?:\s*(?:#|id|number|no\.?)\s*|\s*[:=]\s*|\s+)(-?\d+)\b",
            lower,
        )
        for num_str in num_matches:
            parsed_id = int(num_str)
            if not (0 <= parsed_id <= 3):
                return ExtractionResult(
                    parameters={"archetype_id": parsed_id},
                    is_valid=False,
                    validation_error=(
                        f"Invalid archetype_id '{parsed_id}'. Valid vulnerability archetypes are 0, 1, 2, or 3."
                    ),
                )
            raw_params.setdefault("archetype_id", parsed_id)

        # 2. Fallback to known archetype synonyms if no explicit ID matched
        if "archetype_id" not in raw_params:
            for syn, arch_id in self.ARCHETYPE_SYNONYMS.items():
                if syn in lower:
                    raw_params["archetype_id"] = arch_id
                    break

        # 3. Community identifier if checking specific village, preserving ambiguity metadata
        district_hint = self._extract_district(text)
        comm_name, is_ambig, candidates = self._find_community_in_text(
            text, filter_district=district_hint
        )
        if comm_name:
            raw_params["community_identifier"] = comm_name

        if is_ambig:
            return ExtractionResult(
                parameters=raw_params,
                is_valid=False,
                is_ambiguous=True,
                ambiguous_candidates=candidates,
                validation_error=(
                    f"Ambiguous community '{comm_name}' matches multiple revenue units: "
                    + ", ".join(f"{c['village_name']} in {c['district_name']} ({c['subdistrict_name']})" for c in candidates)
                    + ". Please specify district/subdistrict or Census PC11 ID."
                ),
            )

        try:
            instance = schema_cls(**raw_params)
            return ExtractionResult(
                parameters=instance.model_dump(),
                is_valid=True,
                pydantic_instance=instance,
                is_ambiguous=False,
                ambiguous_candidates=candidates,
            )
        except ValidationError as e:
            return ExtractionResult(
                parameters=raw_params,
                is_valid=False,
                validation_error=str(e),
                is_ambiguous=is_ambig,
                ambiguous_candidates=candidates,
            )
