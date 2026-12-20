"""Context-aware, clause- and negation-aware observation normalizer for Rice SALM.

Replaces brittle substring heuristics with scoped word-boundary rules, explicit
observation precedence, canonical/legacy alias synchronization, and structured
context integration.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from contracts.retrieval import ExplicitObservation, ensure_explicit_observations


# Logical equivalence groups linking canonical 132-concept IDs and legacy IDs
# so candidate scoring and question suppression never double-count the same signal.
OBS_EQUIVALENCE_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("symptom:wavy_lesion_margins", "symptom:water_soaked_wavy_lesion"),
    ("sign:turbid_liquid_water_test", "sign:water_test_cloudy_streaming"),
    ("sign:bacterial_ooze_droplets", "sign:bacterial_ooze_beads"),
    ("sign:yellowish_ooze_from_cut_leaf",),
    ("symptom:diamond_shaped_lesions", "symptom:spindle_shaped_lesion"),
    ("symptom:neck_node_lesion", "symptom:neck_rot_blackened_node"),
    ("symptom:round_oval_spots", "symptom:oval_brown_spots"),
    ("symptom:yellow_halo", "symptom:yellow_halo_around_brown_spot"),
    ("symptom:dried_central_shoot", "symptom:deadheart"),
    ("sign:stem_holes_or_larvae", "sign:stem_borer_damage"),
    ("field_pattern:patchy", "field:patchy_distribution"),
    ("field_pattern:whole_field", "field:uniform_fieldwide_distribution"),
    ("condition:standing_water", "env:standing_water"),
    ("condition:heavy_rain", "env:heavy_rainfall"),
    ("condition:high_humidity", "env:high_humidity"),
    ("condition:heavy_dew", "env:prolonged_dew_periods"),
    ("condition:cool_nights", "env:cool_night_temperatures"),
    ("condition:high_nitrogen", "env:excess_nitrogen_application"),
    ("condition:low_soil_moisture", "env:drought_conditions"),
    ("symptom:recovers_upon_rewatering", "sign:recovers_upon_rewatering"),
    ("sign:sooty_mould_at_base", "sign:sooty_mold_at_base"),
)

# Bidirectional lookup: any observation ID -> tuple of all IDs in its logical group.
OBS_ALIASES: Dict[str, Tuple[str, ...]] = {}
for _group in OBS_EQUIVALENCE_GROUPS:
    for _obs_id in _group:
        OBS_ALIASES[_obs_id] = _group

# Legacy pairs that should stay synchronized in obs_state_map when inferred from text,
# so existing evidence-rules.csv rows and downstream tests work seamlessly.
_LEGACY_SYNC: Dict[str, Tuple[str, ...]] = {
    "symptom:wavy_lesion_margins": ("symptom:water_soaked_wavy_lesion",),
    "symptom:water_soaked_wavy_lesion": ("symptom:wavy_lesion_margins",),
    "sign:turbid_liquid_water_test": ("sign:water_test_cloudy_streaming",),
    "sign:water_test_cloudy_streaming": ("sign:turbid_liquid_water_test",),
    "sign:bacterial_ooze_droplets": ("sign:bacterial_ooze_beads",),
    "sign:bacterial_ooze_beads": ("sign:bacterial_ooze_droplets",),
    "symptom:diamond_shaped_lesions": ("symptom:spindle_shaped_lesion",),
    "symptom:spindle_shaped_lesion": ("symptom:diamond_shaped_lesions",),
    "symptom:neck_node_lesion": ("symptom:neck_rot_blackened_node",),
    "symptom:neck_rot_blackened_node": ("symptom:neck_node_lesion",),
    "symptom:round_oval_spots": ("symptom:oval_brown_spots",),
    "symptom:oval_brown_spots": ("symptom:round_oval_spots",),
    "symptom:yellow_halo": ("symptom:yellow_halo_around_brown_spot",),
    "symptom:yellow_halo_around_brown_spot": ("symptom:yellow_halo",),
    "symptom:dried_central_shoot": ("symptom:deadheart",),
    "symptom:deadheart": ("symptom:dried_central_shoot",),
    "sign:stem_holes_or_larvae": ("sign:stem_borer_damage",),
    "sign:stem_borer_damage": ("sign:stem_holes_or_larvae",),
    "field_pattern:patchy": ("field:patchy_distribution",),
    "field:patchy_distribution": ("field_pattern:patchy",),
    "field_pattern:whole_field": ("field:uniform_fieldwide_distribution",),
    "field:uniform_fieldwide_distribution": ("field_pattern:whole_field",),
    "condition:standing_water": ("env:standing_water",),
    "condition:heavy_rain": ("env:heavy_rainfall",),
    "condition:high_humidity": ("env:high_humidity",),
    "condition:heavy_dew": ("env:prolonged_dew_periods",),
    "condition:cool_nights": ("env:cool_night_temperatures",),
    "condition:high_nitrogen": ("env:excess_nitrogen_application",),
    "condition:low_soil_moisture": ("env:drought_conditions",),
    "symptom:recovers_upon_rewatering": ("sign:recovers_upon_rewatering",),
}

EXPERT_CAUSE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bbacterial\s+leaf\s+streak\b", re.I), "disease:bacterial_leaf_streak"),
    (re.compile(r"\bbacterial\s+(?:leaf\s+)?blight\b", re.I), "disease:bacterial_leaf_blight"),
    (re.compile(r"\bsheath\s+blight\b", re.I), "disease:sheath_blight"),
    (re.compile(r"\bstem\s+rot\b", re.I), "disease:stem_rot"),
    (re.compile(r"\bbrown\s+spot\b", re.I), "disease:brown_spot"),
    (re.compile(r"\b(?:rice\s+|leaf\s+|neck\s+)?blast\b", re.I), "disease:rice_blast"),
    (re.compile(r"\b(?:yellow\s+)?stem\s*borer\b", re.I), "pest:stem_borer"),
    (re.compile(r"\bbrown\s+plant\s*hopper\b|\bbph\b", re.I), "pest:brown_planthopper"),
    (re.compile(r"\bleaf\s*folder\b", re.I), "pest:leaf_folder"),
    (re.compile(r"\biron\s+toxicity\b", re.I), "disorder:iron_toxicity"),
    (re.compile(r"\bnitrogen\s+deficiency\b", re.I), "disorder:nitrogen_deficiency"),
    (re.compile(r"\bwater\s+stress\b|\bdrought\s+stress\b", re.I), "disorder:water_stress"),
)

_EXPERT_ROLE_RE = re.compile(
    r"\b(?:(?:the|an|my|local)\s+)?(?:extension\s+(?:officer|worker|agent)|officer|"
    r"agronomist|plant\s+pathologist|pathologist|specialist|plant\s+clinic|expert)\b",
    re.I,
)
_EXPERT_CONFIRMED_VERB_RE = re.compile(
    r"\b(?:said|told\s+me|confirmed|diagnosed|identified|called\s+it|thinks\s+it\s+is)\b",
    re.I,
)

# Pre-negation and post-negation markers evaluated locally around a regex match.
_PRE_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|zero|none|neither|nor|never|lack(?:ing|s)?|"
    r"free\s+of|can'?t\s+see(?:\s+any)?|cannot\s+see(?:\s+any)?|"
    r"don'?t\s+(?:see|have)(?:\s+any)?|do\s+not\s+(?:see|have)(?:\s+any)?|"
    r"doesn'?t\s+have(?:\s+any)?|did\s+not\s+(?:see|find)(?:\s+any)?|"
    r"didn'?t\s+(?:see|find)(?:\s+any)?|there\s+(?:is|are)\s+no|"
    r"nothing\s+(?:there|like))\b",
    re.I,
)
_POST_NEGATION_RE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:not\s+present|absent|negative|clean|healthy|fine|intact|firm)\b|"
    r"\b(?:stay(?:ed|s)?\s+firm(?:ly)?|stuck\s+firm|firmly\s+attached|held\s+tight|"
    r"nothing\s+(?:came|comes)\s+out|none\s+came\s+out|not\s+dried)\b",
    re.I,
)


def split_clauses(text: str) -> List[str]:
    """Split text into sentences and clause-level segments while preserving order."""
    sentences = [s.strip() for s in re.split(r"[.!?;|\n]+", text) if s.strip()]
    clauses: List[str] = []
    for sent in sentences:
        parts = [
            p.strip()
            for p in re.split(r",|\b(?:but|however|while|whereas|although|though)\b", sent, flags=re.I)
            if p.strip()
        ]
        clauses.extend(parts if parts else [sent])
    return clauses


def split_sentences(text: str) -> List[str]:
    """Split text into sentence-level spans."""
    return [s.strip() for s in re.split(r"[.!?;|\n]+", text) if s.strip()]


@dataclass(frozen=True)
class ObservationRule:
    concept_id: str
    pattern: re.Pattern[str]
    state: str = "TRUE"
    scope: str = "clause"  # "clause" or "sentence"
    allow_negation_flip: bool = True
    require_no_question_only: bool = False


def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.I)


# Negative rules are checked alongside positive rules; explicit FALSE rules take
# precedence over positive lexical guesses within the same concept.
_POSITIVE_RULES: Tuple[ObservationRule, ...] = (
    # --- Bacterial leaf blight / streak tests & symptoms ---
    ObservationRule(
        "sign:turbid_liquid_water_test",
        _compile(
            r"(?:cut\s+(?:a\s+)?(?:leaf|leaves|lesion|section).*?(?:glass\s+of\s+)?(?:clear\s+)?water|"
            r"(?:glass\s+of\s+)?(?:clear\s+)?water.*?(?:cloudy|turbid|milky)\s+(?:liquid|stream|fluid|thread|ooze)|"
            r"(?:cloudy|turbid|milky)\s+(?:liquid|stream|fluid|thread)\s+(?:stream(?:ed|s|ing)?|cam(?:e|es)|issu(?:e|ed|ing))\s+out)"
        ),
        scope="sentence",
    ),
    ObservationRule(
        "sign:yellowish_ooze_from_cut_leaf",
        _compile(
            r"(?:(?:squeez(?:e|ed|ing)(?:\s+test)?|cut(?:ting)?)\s+(?:after\s+cutting\s+|a\s+|the\s+)?(?:leaf|leaves|wilted\s+leaves).*?(?:yellow(?:ish)?|milky)\s+(?:liquid|ooze|fluid)|"
            r"(?:yellow(?:ish)?|milky)\s+(?:liquid|ooze|fluid)\s+(?:cam(?:e|es)|com(?:e|es)|ooz(?:e|ed|es))\s+out(?:\s+of\s+(?:it|the\s+cut))?)"
        ),
        scope="sentence",
    ),
    ObservationRule(
        "sign:bacterial_ooze_droplets",
        _compile(
            r"\b(?:milky\s+(?:drops?|ooze)|sticky\s+(?:yellow\s+)?drops?|bacterial\s+ooze|"
            r"drops?\s+of\s+ooze|ooze\s+(?:beads?|droplets?))\b"
        ),
    ),
    ObservationRule(
        "symptom:wavy_lesion_margins",
        _compile(
            r"\b(?:wavy[- ]?(?:edged?|margins?|lesions?|stripes?)|undulating\s+(?:edges?|margins?)|"
            r"(?:edges?|margins?)\s+(?:of\s+(?:the\s+)?)?(?:stripes?|lesions?)\s+(?:are|look|with)\s+wavy|"
            r"(?:streaks?|lesions?|stripes?)\s+have\s+(?:the\s+)?wavy\s+(?:edges?|margins?)|"
            r"wavy\s+water[- ]?soaked)\b"
        ),
    ),
    ObservationRule(
        "symptom:water_soaked_wavy_lesion",
        _compile(
            r"\b(?:wavy[- ]?(?:edged?|water[- ]?soaked)\s+(?:lesions?|stripes?)|"
            r"water[- ]?soaked\s+(?:yellow[- ]?orange\s+)?(?:stripes?|lesions?)\s+with\s+wavy|"
            r"stripes?\s+on\s+leaf\s+side)\b"
        ),
    ),
    ObservationRule(
        "symptom:narrow_translucent_streaks",
        _compile(
            r"\b(?:narrow\s+(?:,?\s*)?(?:translucent|water[- ]?soaked|wet[- ]?looking)\s+streaks?|"
            r"translucent\s+streaks?|interveinal\s+streaks?|streaks?\s+(?:limited\s+)?between\s+(?:the\s+)?veins)\b"
        ),
    ),
    ObservationRule(
        "symptom:water_soaked_leaf_stripes",
        _compile(
            r"\b(?:wet[- ]?looking\s+(?:yellow(?:ish)?\s+)?(?:stripes?|streaks?)|"
            r"water[- ]?soaked\s+(?:lesions?|stripes?|streaks?)|"
            r"(?:long|wide)\s+(?:yellow(?:ish)?|greenish|dark\s+green)?\s*(?:stripes?|streaks?)\s+on\s+(?:the\s+|my\s+)?leaves|"
            r"(?:yellow(?:ish)?\s+)?(?:stripes?|streaks?)\s+on\s+(?:the\s+|my\s+)?leaves)\b"
        ),
    ),
    ObservationRule(
        "symptom:lesions_tip_to_base",
        _compile(
            r"\b(?:from\s+(?:the\s+)?(?:leaf\s+)?tips?\s+(?:down\s+)?(?:towards?|to)\s+(?:the\s+)?(?:base|bottom)|"
            r"(?:going|spreading|moving|running)\s+(?:down\s+(?:the\s+leaf\s+)?)?(?:towards?|to)\s+(?:the\s+)?(?:base|bottom|shaft)|"
            r"down\s+the\s+leaf\s+towards?\s+(?:the\s+)?(?:base|bottom|shaft)|"
            r"start(?:ing)?\s+(?:at|from)\s+(?:the\s+)?(?:leaf\s+)?tips?|tip\s+to\s+base)\b"
        ),
    ),
    # --- Rice blast & Brown spot ---
    ObservationRule(
        "symptom:diamond_shaped_lesions",
        _compile(
            r"\b(?:(?:diamond|spindle|eye)[- ]?(?:shaped?|like)|"
            r"(?:diamond|spindle|eye)\s+(?:lesions?|spots?|shapes?)|"
            r"elliptic(?:al)?\s+(?:spots?|lesions?)|"
            r"shaped\s+like\s+(?:a\s+|an\s+)?(?:small\s+)?(?:eye|diamond))\b"
        ),
    ),
    ObservationRule(
        "symptom:lesion_pointed_ends",
        _compile(r"\b(?:pointed\s+at\s+(?:both|each)\s+ends?|tapered\s+ends?)\b"),
    ),
    ObservationRule(
        "symptom:lesion_grey_centre_brown_border",
        _compile(
            r"\b(?<!irregular\s)(?<!irregular,\s)(?:(?:gr[ae]y|whitish(?:[- ]gr[ae]y)?|white)\s+(?:in\s+the\s+middle|cent(?:re|er)s?)\s+(?:with|and)\s+(?:a\s+)?(?:dark\s+|reddish[- ]?)?brown(?:ish)?\s+(?:edges?|margins?|borders?)|"
            r"(?:gr[ae]y|whitish)\s+(?:diamond(?:[- ]?shaped)?\s+)?(?:marks?|spots?|lesions?)\s+with\s+(?:a\s+)?(?:dark\s+|reddish[- ]?)?brown(?:ish)?\s+(?:edges?|margins?|borders?)|"
            r"(?:gr[ae]y|whitish)\s+cent(?:re|er)s?\b)"
        ),
    ),
    ObservationRule(
        "symptom:round_oval_spots",
        _compile(
            r"\b(?:(?:small\s+|tiny\s+)?(?:circular|round|oval)\s+(?:to\s+oval\s+)?(?:dark\s+)?brown\s+(?:spots?|dots?|lesions?)|"
            r"(?:round|oval|circular)\s+(?:or\s+(?:oval|round)\s+)?(?:spots?|lesions?)|"
            r"sesame[- ]?(?:like|seed)?\s+spots?|resembl(?:e|ing)\s+sesame\s+seeds?|like\s+sesame\s+seeds?|pepper\s+spots?)\b"
        ),
    ),
    ObservationRule(
        "symptom:yellow_halo",
        _compile(r"\b(?:yellow\s+(?:halo|ring|border)s?\s+around|surrounded\s+by\s+(?:a\s+)?yellow\s+(?:ring|halo|border)|chlorotic\s+halo)\b"),
    ),
    ObservationRule(
        "sign:gray_spore_felt",
        _compile(r"\b(?:gr[ae]y\s+(?:velvety\s+)?(?:spore|mold|mould|fuzz)|velvety\s+(?:fuzz|gr[ae]y|mycelium)|ash[- ]?colored\s+mold)\b"),
    ),
    ObservationRule(
        "symptom:neck_node_lesion",
        _compile(
            r"\b(?:neck\s+rot|blackened\s+(?:panicle\s+)?(?:neck|node)|broken\s+neck|"
            r"(?:gr[ae]y[- ]?brown|gray[- ]?brown|black|brown\s+and\s+black)\s+(?:mark|lesion|ring|band)s?\s+(?:just\s+)?(?:under|below|around)\s+(?:the\s+)?(?:panicle|joints?|nodes?)|"
            r"(?:around|at)\s+(?:the\s+)?(?:joints?|nodes?|panicle\s+neck).*?(?:brown\s+and\s+black|gr[ae]y[- ]?brown|black(?:ened)?)\s+(?:mark|lesion|ring|band)s?|"
            r"(?:joints?|nodes?)\s+are\s+(?:brown|black|blackened|rotted))\b"
        ),
        scope="sentence",
    ),
    ObservationRule(
        "symptom:stem_breaking_at_node",
        _compile(r"\bstems?\s+(?:are\s+)?breaking\s+at\s+(?:the\s+)?(?:joints?|nodes?)\b"),
    ),
    ObservationRule(
        "symptom:collar_rot",
        _compile(r"\b(?:collar\s+rot|collar\s+blast|rotting\s+at\s+(?:the\s+)?leaf\s+collar)\b"),
    ),
    ObservationRule(
        "symptom:white_empty_panicles",
        _compile(
            r"\b(?:white(?:,\s*|\s+)empty\s+(?:panicles?|heads?)|"
            r"(?:panicles?|heads?)\s+(?:look|are|have\s+turned|turned)\s+(?:empty|white)|"
            r"white\s+(?:panicles?|heads?)|whiteheads?|empty\s+white\s+(?:panicles?|heads?)|"
            r"grains?\s+(?:look|are)\s+empty)\b"
        ),
    ),
    ObservationRule(
        "symptom:shrivelled_discoloured_grain",
        _compile(
            r"\b(?:(?:small|thin|shrivelled|shriveled|discolou?red)(?:,?\s*(?:and\s+)?(?:small|thin|shrivelled|shriveled|discolou?red))*\s+grains?|"
            r"grains?\s+(?:are\s+)?(?:small|thin|shrivelled|shriveled|discolou?red)(?:,?\s*(?:and\s+)?(?:small|thin|shrivelled|shriveled|discolou?red))*)\b"
        ),
    ),
    # --- Sheath blight & Stem rot ---
    ObservationRule(
        "symptom:sheath_lesions",
        _compile(
            r"\b(?:(?:oval|greenish[- ]?gr[ae]y|gr[ae]y[- ]?green|wet[- ]?looking|water[- ]?soaked)\s+(?:spots?|lesions?|patches?)\s+(?:on|around)\s+(?:the\s+)?(?:lower\s+)?sheaths?|"
            r"(?:on|at)\s+(?:the\s+)?(?:lower\s+)?sheaths?.*?(?:lesions?|spots?|patches?|marks?)|"
            r"(?:marks?|spots?|lesions?|patches?)\s+(?:started\s+on|on|spreading\s+around)\s+(?:the\s+)?(?:lower\s+)?sheaths?|"
            r"(?:gr[ae]y[- ]?green|greenish[- ]?gr[ae]y)\s+patches?.*?sheaths?|"
            r"(?:lower\s+)?sheaths?\s+(?:have|with)\s+(?:oval\s+|greenish[- ]?gr[ae]y\s+|gr[ae]y[- ]?green\s+)?(?:lesions?|spots?|patches?)|"
            r"lesions?\s+on\s+(?:the\s+)?(?:leaf\s+)?sheaths?|snakeskin|banded\s+blight)\b"
        ),
        scope="sentence",
    ),
    ObservationRule(
        "symptom:sheath_rotting",
        _compile(r"\b(?:(?:lower\s+)?sheaths?\s+(?:is|are)\s+rotting|sheath\s+rot(?:ting)?|rotting\s+(?:lower\s+)?sheaths?)\b"),
    ),
    ObservationRule(
        "symptom:black_stem_lesions",
        _compile(r"\b(?:black\s+(?:lesions?|spots?|marks?|rot)\s+on\s+(?:the\s+)?(?:lower\s+)?stems?|blackened\s+(?:lower\s+)?stems?)\b"),
    ),
    ObservationRule(
        "symptom:irregular_grey_white_lesions_brown_margin",
        _compile(
            r"\b(?:irregular\s+(?:patches?|lesions?|spots?).*?(?:gr[ae]y(?:ish)?[- ]?white|white)\s*(?:in\s+the\s+middle|cent(?:re|er)s?)\s*(?:with|and)\s*browns?\s+(?:edges?|margins?|borders?)|"
            r"irregular\s+(?:,?\s*)?(?:gr[ae]y[- ]?white|gr[ae]yish[- ]?white)\s+(?:in\s+the\s+middle|cent(?:re|er)s?)\s+(?:with|and)\s+browns?\s+(?:edges?|margins?|borders?))\b"
        ),
        scope="sentence",
    ),
    ObservationRule(
        "symptom:lesions_spreading_upward",
        _compile(
            r"\b(?:spreading\s+up(?:ward)?\s+(?:to|towards)\s+(?:the\s+)?upper\s+leaves|"
            r"climbing\s+up\s+(?:to\s+)?(?:the\s+)?leaves|"
            r"moving\s+up\s+(?:towards?\s+(?:the\s+)?)?(?:the\s+)?(?:flag\s+leaf|upper\s+leaves|stem))\b"
        ),
    ),
    ObservationRule(
        "sign:sclerotia",
        _compile(r"\b(?:sclerotia|mustard[- ]?seed|brown\s+balls?\s+on\s+(?:the\s+)?sheath)\b"),
    ),
    # --- Stem borer ---
    ObservationRule(
        "symptom:dried_central_shoot",
        _compile(
            r"\b(?:dead\s*hearts?|dead\s+central\s+(?:shoot|tiller|leaves?)s?|dried\s+central\s+shoots?|"
            r"central\s+(?:shoot|tiller|leaf|leaves)s?(?:\s+\w+){0,4}\s+(?:has|have|is|are)\s+(?:dying|died|dead|dried(?:\s+up)?|turning\s+brown))\b"
        ),
    ),
    ObservationRule(
        "sign:stem_borer_moths",
        _compile(r"\byellow\s+moths?\b"),
    ),
    ObservationRule(
        "symptom:base_stem_rotting",
        _compile(
            r"\b(?:(?:rotting|decaying)\s+at\s+(?:the\s+)?(?:base|soil\s+line)|"
            r"lower\s+parts?\s+of\s+(?:my\s+|the\s+)?plants?\s+(?:are|is)\s+rotting)\b"
        ),
    ),
    ObservationRule(
        "symptom:unfamiliar_galls_or_deformity",
        _compile(
            r"\b(?:galls?|twisted\s+into\s+spirals?|never\s+seen\s+this\s+before)\b"
        ),
    ),
    ObservationRule(
        "symptom:dead_tillers",
        _compile(r"\b(?:(?:some|many)?\s*tillers?(?:\s+\w+){0,4}\s+(?:are|have)\s+(?:dead|died|dried)|dead\s+tillers?)\b"),
    ),
    ObservationRule(
        "sign:stem_holes_or_larvae",
        _compile(
            r"\b(?:(?:tiny|small|bore|entry|exit)?\s*holes?\s+in\s+(?:the\s+)?(?:lower\s+)?stems?|"
            r"frass|larva(?:e)?|caterpillar|feeding\s+tunnels?|"
            r"chewed,?\s+(?:brown(?:ish)?|sawdust[- ]?like)\s+material(?:\s+inside\s+(?:the\s+)?stem)?|"
            r"(?:opened|split).*?stems?.*?(?:worms?|larva(?:e)?|caterpillar|borer)|"
            r"small\s+worms?\s+inside)\b"
        ),
        scope="sentence",
    ),
    ObservationRule(
        "sign:egg_masses",
        _compile(r"\b(?:egg\s+masses|rows?\s+of\s+(?:pale[- ]?)?yellow\s+eggs)\b"),
    ),
    # --- Brown planthopper, Leaf folder, Iron toxicity ---
    ObservationRule(
        "sign:planthoppers_at_tiller_base",
        _compile(
            r"\b(?:(?:brown|whitish|small|tiny)?\s*(?:plant\s*hoppers?|hoppers?)\s+(?:at|near)\s+(?:the\s+)?(?:base|tillers?|stems?|water)|"
            r"brown\s+plant\s*hoppers?|planthoppers?)\b"
        ),
    ),
    ObservationRule(
        "symptom:hopperburn",
        _compile(r"\b(?:hopper\s*burn)\b"),
    ),
    ObservationRule(
        "sign:sooty_mould_at_base",
        _compile(r"\b(?:sooty\s+mou?ld)\b"),
    ),
    ObservationRule(
        "symptom:folded_leaves_or_silk",
        _compile(
            r"\b(?:(?:leaves?|blades?)\s+(?:are\s+)?(?:folded|rolled|fastened|held|stitched|webbed)\s+(?:together\s+|lengthwise\s+)?(?:with|by)\s+silk|"
            r"silk\s+(?:strands?|threads?)|leaf\s*folder)\b"
        ),
    ),
    ObservationRule(
        "symptom:longitudinal_white_transparent_streaks",
        _compile(
            r"\b(?:(?:white|clear|transparent)\s+(?:or\s+(?:clear|transparent)\s+)?(?:longitudinal\s+)?(?:streaks?|stripes?).*?(?:scrap|green\s+tissue)|"
            r"scraped\s+(?:the\s+)?green\s+(?:leaf\s+)?tissue)\b"
        ),
        scope="sentence",
    ),
    ObservationRule(
        "symptom:leaf_bronzing",
        _compile(
            r"\b(?:bronzing|bronze\s+(?:leaves?|spots?|tinge)|"
            r"(?:tiny|small)\s+(?:reddish[- ]?brown|orange[- ]?brown|rusty)\s+spots?\s+(?:from|at)\s+(?:the\s+)?(?:leaf\s+)?tips?)\b"
        ),
    ),
    ObservationRule(
        "condition:acid_iron_rich_soil",
        _compile(r"\b(?:acid(?:ic)?\s+(?:sulfate\s+)?soil|iron[- ]?rich\s+soil|rusty\s+(?:film|scum|water))\b"),
    ),
    # --- Nitrogen deficiency & Water stress & general shared symptoms ---
    ObservationRule(
        "symptom:uniform_older_leaf_chlorosis",
        _compile(
            r"\b(?:(?:lowest|oldest|lower|bottom)(?:\s+(?:lowest|oldest|lower|bottom))?\s+(?:leaves?|foliage).*?(?:yellow|pale|chlorotic|chlorosis)|"
            r"(?:yellow(?:ing)?|pale|chlorosis).*?(?:lowest|oldest|lower|bottom)(?:\s+(?:lowest|oldest|lower|bottom))?\s+(?:leaves?|foliage))\b"
        ),
        scope="sentence",
    ),
    ObservationRule(
        "symptom:leaf_yellowing",
        _compile(
            r"\b(?:leaves?\s+(?:are|were|have\s+become)\s+(?:turning\s+|turn\s+)?(?:pale\s+)?yellow(?:ing)?|"
            r"(?:pale\s+)?yellow(?:ing)?\s+(?:leaves?|plants?|foliage)|uniformly\s+pale\s+yellow|chlorosis)\b"
        ),
    ),
    ObservationRule(
        "symptom:stunted_growth",
        _compile(r"\b(?:stunted\s+(?:growth|plants?)|not\s+growing\s+tall|few\s+tillers|reduced\s+tillering)\b"),
    ),
    ObservationRule(
        "symptom:leaf_rolling_folding",
        _compile(
            r"\b(?:leaves?\s+(?:are\s+)?(?:rolling|curling|rolled|curled)\s+(?:up\s+)?(?:inward|into\s+tubes?|like\s+needles?)|"
            r"inward\s+leaf\s+roll(?:ing)?|needle[- ]?like\s+leaves?)\b"
        ),
    ),
    ObservationRule(
        "symptom:recovers_upon_rewatering",
        _compile(
            r"\b(?:unroll|uncurl|recover(?:ed|s)?\s+(?:after|upon)\s+(?:rain|watering|irrigation)|"
            r"green\s+again\s+after\s+watering)\b"
        ),
    ),
    ObservationRule(
        "symptom:leaf_tip_margin_necrosis",
        _compile(r"\b(?:burnt\s+(?:leaf\s+)?(?:tips?|edges?)|browning\s+leaf\s+edges?|leaf\s+tip\s+drying)\b"),
    ),
    ObservationRule(
        "symptom:leaf_spots",
        _compile(
            r"\b(?:(?:spots?|lesions?|marks?)\s+on\s+(?:my\s+|the\s+)?(?:rice\s+)?leaves?|"
            r"leaf\s+(?:spots?|lesions?)|spotted\s+leaves?)\b"
        ),
    ),
    ObservationRule(
        "symptom:stems_breaking_lodging",
        _compile(r"\b(?:stems?(?:\s+\w+){0,4}\s+(?:are\s+)?(?:breaking|broken)|plants?\s+(?:are\s+)?falling\s+over|lodging)\b"),
    ),
    ObservationRule(
        "symptom:grey_marks_on_stem",
        _compile(r"\b(?:gr[ae]y\s+marks?\s+on\s+(?:the\s+)?stems?)\b"),
    ),
    ObservationRule(
        "symptom:wilting",
        _compile(
            r"\b(?:(?:plants?|seedlings?|rice)\s+(?:are|is)\s+(?:starting\s+to\s+)?wilt(?:ing)?|"
            r"wilted\s+(?:plants?|seedlings?|leaves?|shoots?)|wilt(?:ed|ing)\s+(?:fast|rapidly|in\s+\w+\s+days?)|"
            r"wither(?:ing|ed)|drying\s+up\s+in\s+patches)\b"
        ),
    ),
    ObservationRule(
        "symptom:plants_dying",
        _compile(r"\b(?:(?:plants?|rice|seedlings?)(?:\s+\w+){0,6}\s+(?:are|have)\s+(?:dying|died)|killed\s+(?:many\s+)?plants?)\b"),
    ),
    ObservationRule(
        "symptom:leaf_drying",
        _compile(
            r"\b(?:leaves?\s+(?:are|were|have\s+become)?\s*(?:drying(?:\s+out|\s+up)?|dying\s+up|wither(?:ing|ed)?|(?:\w+\s+and\s+)?dry)|"
            r"(?:drying|dying)\s+from\s+(?:the\s+)?bottom\s+up|dried[- ]?out\s+leaves?|withering)\b"
        ),
    ),
    ObservationRule(
        "symptom:leaf_death",
        _compile(
            r"\b(?:widespread\s+death\s+of\s+leaves|leaf\s+death|"
            r"(?:leaves?|foliage)(?:\s+\w+){0,3}\s+(?:are|were|have)\s+(?:dying|died)(?!\s+up\b)|"
            r"(?:dead|dying)\s+leaves?|killing\s+of\s+leaves)\b"
        ),
    ),
    ObservationRule(
        "symptom:seedling_yellowing_browning",
        _compile(
            r"\b(?:seedlings?\s+(?:are\s+)?(?:turning\s+)?(?:yellow(?:ing)?|brown(?:ing)?|wilt(?:ing|ed)?)|"
            r"nursery\s+(?:plants?|seedlings?)\s+(?:turning\s+)?(?:yellow|brown))\b"
        ),
    ),
    ObservationRule(
        "symptom:plants_unhealthy_unspecified",
        _compile(r"\b(?:don'?t\s+look\s+good|look(?:ing)?\s+(?:really\s+)?(?:unhealthy|bad)|something\s+(?:is\s+)?wrong\s+with\s+my\s+rice)\b"),
    ),
    # --- Field patterns ---
    ObservationRule(
        "field_pattern:circular_patches",
        _compile(r"\b(?:(?:roughly\s+)?round\s+patches|circular\s+(?:patches|pattern))\b"),
    ),
    ObservationRule(
        "field_pattern:patchy",
        _compile(r"\b(?:in\s+patches|patchy|one\s+part\s+of\s+(?:my|the)\s+field|isolated\s+(?:patches|clusters|clumps))\b"),
    ),
    ObservationRule(
        "field_pattern:whole_field",
        _compile(
            r"\b(?:(?:whole|entire|most\s+of)\s+(?:my|the)\s+field\s+(?:is\s+)?(?:uniformly\s+)?(?:pale\s+)?(?:affected|yellow|yellowing)|"
            r"all\s+over\s+(?:my|the)\s+field|uniform(?:ly)?\s+across\s+(?:the\s+)?(?:entire\s+)?field)\b"
        ),
    ),
    # --- Environmental & management conditions ---
    ObservationRule(
        "condition:high_nitrogen",
        _compile(r"\b(?:(?:a\s+)?lot\s+of\s+(?:urea|nitrogen|fertilis?er)|lots\s+of\s+(?:urea|nitrogen|fertilis?er)|excess(?:ive)?\s+nitrogen|heavy\s+(?:urea|nitrogen))\b"),
    ),
    ObservationRule(
        "condition:dense_planting",
        _compile(r"\b(?:planted\s+(?:very\s+)?close\s+together|very\s+thick|dense\s+(?:canopy|planting)|close\s+spacing)\b"),
    ),
    ObservationRule(
        "condition:hot_weather",
        _compile(r"\b(?:very\s+hot|hot\s+weather|around\s+(?:2[5-9]|3[0-5])\s*(?:degrees|°c)|warm\s+weather)\b"),
    ),
    ObservationRule(
        "condition:high_humidity",
        _compile(r"\b(?:(?:very\s+)?humid(?:\s+weather)?|high\s+(?:relative\s+)?humidity|damp\s+air)\b"),
    ),
    ObservationRule(
        "condition:frequent_rain",
        _compile(r"\b(?:rainy\s+season|rain\s+for\s+days|frequent\s+rain|lots\s+of\s+rain|prolonged\s+rain)\b"),
    ),
    ObservationRule(
        "condition:heavy_rain",
        _compile(r"\b(?:heavy\s+rain(?:fall)?|downpour|rainstorm)\b"),
    ),
    ObservationRule(
        "condition:strong_wind",
        _compile(r"\b(?:strong\s+winds?|storm|typhoon|cyclone)\b"),
    ),
    ObservationRule(
        "condition:heavy_dew",
        _compile(r"\b(?:heavy\s+(?:morning\s+)?dew|dew\s+every\s+morning|leaves?\s+never\s+dry|prolonged\s+dew|misty\s+nights?)\b"),
    ),
    ObservationRule(
        "condition:cool_nights",
        _compile(r"\b(?:cool\s+nights?|chilly\s+nights?|cold\s+night\s+air)\b"),
    ),
    ObservationRule(
        "condition:low_soil_moisture",
        _compile(r"\b(?:dry\s+soil|drought(?:\s+conditions?)?|soil\s+is\s+(?:very\s+)?dry|field\s+dried\s+out)\b"),
    ),
    ObservationRule(
        "condition:standing_water",
        _compile(r"\b(?:standing\s+water|stagnant\s+water|water\s+stayed\s+in\s+(?:the\s+)?field)\b"),
    ),
    ObservationRule(
        "condition:flooded_field",
        _compile(r"\b(?:(?:field|nursery)\s+(?:is\s+|has\s+)?(?:always\s+)?flooded|flooded\s+(?:field|paddy))\b"),
    ),
    ObservationRule(
        "condition:deepwater_continuous_flooding",
        _compile(r"\b(?:deepwater\s+rice|stays?\s+flooded|always\s+flooded)\b"),
    ),
    ObservationRule(
        "condition:rapid_spread",
        _compile(r"\b(?:in\s+(?:just\s+)?(?:a\s+)?(?:few|two|three|3)\s+days|overnight|suddenly|within\s+(?:a\s+few\s+)?days)\b"),
    ),
    ObservationRule(
        "env:nutrient_depleted_poor_soil",
        _compile(r"\b(?:poor\s+(?:sandy\s+)?soil|infertile\s+soil|potassium\s+deficient|low\s+(?:soil\s+)?fertility|nutrient[- ]?depleted)\b"),
    ),
)

# Explicit negative rules (override positive guesses when matched directly).
_NEGATIVE_RULES: Tuple[ObservationRule, ...] = (
    ObservationRule(
        "symptom:wavy_lesion_margins",
        _compile(
            r"\b(?:(?:no|without|zero|lack(?:ing)?)\s+(?:wavy\s+(?:edges?|margins?|lesions?|stripes?)|(?:edges?|margins?)(?=\s+that\s+are\s+wavy))|"
            r"(?:no|without|zero)\s+lesions?(?!\s+on\s+(?:the\s+)?(?:leaf\s+)?sheaths?)|"
            r"not\s+wavy|straight\s+edges?)\b"
        ),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "sign:turbid_liquid_water_test",
        _compile(r"\b(?:clear\s+water\s+(?:only|test\s+negative)|negative\s+water\s+test|no\s+(?:cloudy|bacterial)\s+stream)\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "sign:yellowish_ooze_from_cut_leaf",
        _compile(
            r"\b(?:(?:no|without|zero)\s+(?:yellow(?:ish)?\s+)?(?:ooze|liquid)|"
            r"squeez(?:e|ed|ing).*?(?:nothing|no\s+(?:ooze|liquid))\s+(?:came|comes)\s+out)\b"
        ),
        state="FALSE",
        scope="sentence",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "sign:bacterial_ooze_droplets",
        _compile(r"\b(?:no|zero|without)\s+(?:bacterial\s+)?(?:ooze|drops?|droplets?|beads?)\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:uniform_older_leaf_chlorosis",
        _compile(r"\b(?:(?:bottom|lower|lowest)\s+leaves?\s+(?:are\s+)?(?:green|healthy))\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:leaf_rolling_folding",
        _compile(r"\b(?:no\s+leaf\s+rolling)\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:diamond_shaped_lesions",
        _compile(r"\b(?:no\s+(?:spindle|diamond)[- ]?(?:shaped\s+)?(?:lesions?|spots?)|no\s+gr[ae]y\s+cent(?:re|er))\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:neck_node_lesion",
        _compile(r"\b(?:no\s+neck\s+rot|no\s+(?:marks?|lesions?)\s+on\s+(?:the\s+)?necks?|panicle\s+(?:neck\s+)?(?:is\s+)?healthy)\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:round_oval_spots",
        _compile(r"\b(?:no\s+(?:oval|round|sesame)\s+spots?)\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:yellow_halo",
        _compile(
            r"\b(?:(?:no|without)\s+(?:any\s+)?yellow\s+(?:ring|halo|border)|"
            r"can'?t\s+see\s+(?:any\s+)?yellow\s+(?:ring|halo))\b"
        ),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:sheath_lesions",
        _compile(
            r"\b(?:(?:no|without|zero)\s+(?:spots?|lesions?|marks?)\s+on\s+(?:the\s+)?(?:leaf\s+)?sheaths?|"
            r"not\s+seeing\s+any\s+lesions?\s+on\s+(?:the\s+)?(?:leaf\s+)?sheaths?|"
            r"(?:leaf\s+)?sheaths?\s+(?:look|are)\s+(?:clean|healthy|fine)|"
            r"(?:checked|inspected)\s+(?:the\s+)?sheaths?.*?(?:nothing\s+there|no\s+spots?|no\s+lesions?|clean))\b"
        ),
        state="FALSE",
        scope="sentence",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "sign:sclerotia",
        _compile(r"\b(?:(?:no|without|zero)\s+sclerotia|not\s+seeing(?:\s+any)?(?:.*?\s)sclerotia)\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "sign:stem_holes_or_larvae",
        _compile(r"\b(?:no\s+bore\s*holes?|no\s+(?:caterpillars?|larva(?:e)?|frass)(?:\s+(?:or\s+(?:caterpillars?|larva(?:e)?|frass|insect\s+frass))*)?)\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:wilting",
        _compile(r"\b(?:(?:plants?|crops?|rice)\s+(?:are|is)\s+not\s+wilting|not\s+wilting)\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:dried_central_shoot",
        _compile(
            r"\b(?:central\s+(?:shoot|tiller)s?\s+(?:are|is)\s+(?:fine|healthy|green|not\s+dried)|"
            r"no\s+dead\s*hearts?)\b"
        ),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:white_empty_panicles",
        _compile(r"\bno\s+white(?:,\s*|\s+)empty\s+(?:panicles?|heads?)|no\s+whiteheads?\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "symptom:lesion_presence",
        _compile(r"\b(?:(?:no|zero)\s+(?:spots?|lesions?)(?!\s+on\s+(?:the\s+)?(?:leaf\s+)?sheaths?)|no\s+spots\s+or\s+lesions)\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
    ObservationRule(
        "field_pattern:circular_patches",
        _compile(r"\b(?:not\s+in\s+(?:round|circular)\s+patches|(?:lack|absence)\s+of\s+(?:infection\s+in\s+a\s+)?circular\s+(?:field\s+)?pattern|no\s+circular\s+(?:field\s+)?pattern)\b"),
        state="FALSE",
        allow_negation_flip=False,
    ),
)

_WHITEHEAD_PULL_POS_RE = _compile(
    r"(?:(?:white\s*(?:panicles?|heads?|empty\s+(?:panicles?|heads?))|panicles?|heads?|head\s+and\s+stem|they|every\s+single\s+one)\s*"
    r"(?:slides?|slid|pulls?|pulled|came|comes)\s+(?:right\s+out|out\s+(?:very\s+)?easily)|"
    r"(?:whiteheads?|every\s+single\s+one).*?separated\s+effortlessly|slid\s+right\s+out(?:\s+from\s+the\s+stem)?)"
)
_WHITEHEAD_PULL_NEG_RE = _compile(
    r"(?:pull(?:ed|ing)?.*?(?:white\s*(?:panicles?|heads?)|panicles?|heads?|them)|"
    r"(?:white\s*(?:panicles?|heads?)|panicles?|heads?)\s+.*?(?:pulled|pull|pulling)).*?"
    r"(?:stay(?:ed|s)?\s+firm(?:ly)?|stuck\s+firm|firmly\s+attached|remain(?:s|ed)?\s+attached|none\s+came\s+out|"
    r"not\s+(?:easily\s+)?pulled|stay(?:ed)?\s+intact|held\s+tight|don'?t\s+pull\s+out|do\s+not\s+pull\s+out)|"
    r"(?:white\s*(?:panicles?|heads?)|panicles?|heads?)\s+(?:do\s+not|don'?t|won'?t|did\s+not|didn'?t)\s+(?:pull|slide|come)\s+out"
)
_DEADHEART_PULL_POS_RE = _compile(
    r"(?:central\s+(?:shoot|tiller)s?|dead\s*hearts?|wilted\s+shoots?|shoots?|they)\s*"
    r"(?:pull(?:s|ed)?|slid(?:e|es)|com(?:e|es))\s+out\s+(?:very\s+)?easily"
)
_DEADHEART_PULL_NEG_RE = _compile(
    r"(?:(?:central\s+(?:shoot|tiller)s?|wilted\s+shoots?|dead\s*hearts?|shoots?).*?"
    r"(?:don'?t\s+pull\s+out|do\s+not\s+pull\s+out|stay(?:ed)?\s+firm|firmly\s+attached|"
    r"are\s+firm|stuck|not\s+easily\s+pulled))"
)


def _has_local_negation(segment: str, match: re.Match[str]) -> bool:
    """Check whether a match is locally negated within the clause/sentence window."""
    pre_window = segment[max(0, match.start() - 45) : match.start()]
    post_window = segment[match.end() : min(len(segment), match.end() + 40)]
    return bool(_PRE_NEGATION_RE.search(pre_window) or _POST_NEGATION_RE.search(post_window))


def _set_obs(
    obs_state_map: Dict[str, str],
    explicit_keys: set[str],
    concept_id: str,
    state: str,
    *,
    force_false: bool = False,
) -> None:
    """Set observation state without ever overwriting explicit_obs."""
    if concept_id in explicit_keys:
        return
    if concept_id in obs_state_map and obs_state_map[concept_id] == "FALSE" and not force_false:
        return
    obs_state_map[concept_id] = state
    for alias in _LEGACY_SYNC.get(concept_id, ()):
        if alias not in explicit_keys:
            if alias in obs_state_map and obs_state_map[alias] == "FALSE" and not force_false:
                continue
            obs_state_map[alias] = state


def extract_expert_confirmed_causes(user_text: str) -> List[str]:
    """Return canonical cause IDs explicitly confirmed by an extension/expert in text."""
    confirmed: List[str] = []
    for sentence in split_sentences(user_text):
        if _EXPERT_ROLE_RE.search(sentence) and _EXPERT_CONFIRMED_VERB_RE.search(sentence):
            for pat, cause_id in EXPERT_CAUSE_PATTERNS:
                if pat.search(sentence) and cause_id not in confirmed:
                    confirmed.append(cause_id)
    return confirmed


def normalize_observations(
    user_text: str,
    explicit_obs: Optional[List[ExplicitObservation]] = None,
    context: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Normalize text and structured inputs into 3-valued KG observation states."""
    obs_state_map: Dict[str, str] = {}
    explicit_keys: set[str] = set()

    for item in ensure_explicit_observations(explicit_obs):
        tid = item["term_id"]
        obs_state_map[tid] = item["state"]
        explicit_keys.add(tid)

    # Project structured context fields when provided.
    if isinstance(context, dict):
        prod_sys = context.get("production_system_id") or ""
        if prod_sys == "production_system:deepwater":
            _set_obs(obs_state_map, explicit_keys, "condition:deepwater_continuous_flooding", "TRUE")

    text = (user_text or "").strip()
    if not text:
        return obs_state_map

    sentences = split_sentences(text)
    clauses = split_clauses(text)

    # 1. Apply positive rules with local negation detection.
    for rule in _POSITIVE_RULES:
        segments = sentences if rule.scope == "sentence" else clauses
        for seg in segments:
            for match in rule.pattern.finditer(seg):
                if rule.allow_negation_flip and _has_local_negation(seg, match):
                    _set_obs(obs_state_map, explicit_keys, rule.concept_id, "FALSE", force_false=True)
                else:
                    _set_obs(obs_state_map, explicit_keys, rule.concept_id, rule.state)

    # 2. Apply explicit negative rules (overriding earlier positive guesses if needed).
    for rule in _NEGATIVE_RULES:
        segments = sentences if rule.scope == "sentence" else clauses
        for seg in segments:
            if rule.pattern.search(seg):
                _set_obs(obs_state_map, explicit_keys, rule.concept_id, "FALSE", force_false=True)

    # 3. Cross-clause pull-test disambiguation (whitehead vs deadheart).
    doc_has_whitehead = obs_state_map.get("symptom:white_empty_panicles") == "TRUE" or bool(
        re.search(r"\b(?:white\s*(?:panicles?|heads?)|whiteheads?|empty\s+heads?)\b", text, re.I)
    )
    doc_has_deadheart = (
        obs_state_map.get("symptom:dried_central_shoot") == "TRUE"
        or obs_state_map.get("symptom:dead_tillers") == "TRUE"
        or obs_state_map.get("symptom:wilting") == "TRUE"
        or bool(re.search(r"\b(?:central\s+(?:shoot|tiller)s?|dead\s*hearts?|wilted\s+shoots?|tillers?)\b", text, re.I))
    )
    for sent in sentences:
        has_whitehead_ctx = bool(re.search(r"\b(?:white\s*(?:panicles?|heads?)|whiteheads?|panicles?|heads?)\b", sent, re.I))
        has_deadheart_ctx = bool(re.search(r"\b(?:central\s+(?:shoot|tiller)s?|dead\s*hearts?|wilted\s+shoots?|tillers?)\b", sent, re.I))
        pronoun_pull_ctx = bool(re.search(r"\b(?:they|them)\b", sent, re.I))

        if _WHITEHEAD_PULL_NEG_RE.search(sent) or (
            doc_has_whitehead and not doc_has_deadheart and pronoun_pull_ctx and re.search(r"(?:stay(?:ed|s)?\s+firm|stuck\s+firm|firmly\s+attached|none\s+came\s+out|don'?t\s+pull\s+out|do\s+not\s+(?:pull|slide)\s+out)", sent, re.I)
        ):
            _set_obs(obs_state_map, explicit_keys, "sign:whitehead_pulls_out_easily", "FALSE", force_false=True)
        elif (has_whitehead_ctx or (doc_has_whitehead and not doc_has_deadheart and pronoun_pull_ctx)) and _WHITEHEAD_PULL_POS_RE.search(sent):
            _set_obs(obs_state_map, explicit_keys, "sign:whitehead_pulls_out_easily", "TRUE")

        if _DEADHEART_PULL_NEG_RE.search(sent) or (
            doc_has_deadheart and not doc_has_whitehead and (has_deadheart_ctx or pronoun_pull_ctx) and re.search(r"(?:don'?t\s+pull\s+out|do\s+not\s+(?:pull|slide)\s+out|stay(?:ed)?\s+firm|firmly\s+attached)", sent, re.I)
        ):
            _set_obs(obs_state_map, explicit_keys, "sign:dead_shoot_pulls_out_easily", "FALSE", force_false=True)
        elif (has_deadheart_ctx or (doc_has_deadheart and not doc_has_whitehead and pronoun_pull_ctx)) and _DEADHEART_PULL_POS_RE.search(sent):
            _set_obs(obs_state_map, explicit_keys, "sign:dead_shoot_pulls_out_easily", "TRUE")

    # Cross-sentence circular/oval spot and grey-center+brown-border recognition
    if (
        obs_state_map.get("symptom:round_oval_spots") != "FALSE"
        and (obs_state_map.get("symptom:leaf_spots") == "TRUE" or re.search(r"\bspots?\b", text, re.I))
        and re.search(r"\b(?:circular|round|oval)\s+(?:or\s+(?:circular|round|oval)\b)?", text, re.I)
        and not re.search(r"\b(?:round|circular)\s+patches\b", text, re.I)
        and not re.search(r"\bno\s+(?:oval|round|circular)\s+spots?\b", text, re.I)
    ):
        _set_obs(obs_state_map, explicit_keys, "symptom:round_oval_spots", "TRUE")

    if (
        obs_state_map.get("symptom:lesion_grey_centre_brown_border") != "FALSE"
        and obs_state_map.get("symptom:irregular_grey_white_lesions_brown_margin") != "TRUE"
        and re.search(r"\bgr[ae]y(?:ish)?\s+(?:spots?|lesions?|marks?)\b", text, re.I)
        and re.search(r"\bbrown(?:ish)?\s+(?:borders?|edges?|margins?)\b", text, re.I)
    ):
        _set_obs(obs_state_map, explicit_keys, "symptom:lesion_grey_centre_brown_border", "TRUE")

    # Disambiguate irregular sheath-blight grey-white patches from blast leaf spots
    if (
        obs_state_map.get("symptom:irregular_grey_white_lesions_brown_margin") == "TRUE"
        and "symptom:lesion_grey_centre_brown_border" in obs_state_map
        and "symptom:lesion_grey_centre_brown_border" not in explicit_keys
        and obs_state_map.get("symptom:diamond_shaped_lesions") != "TRUE"
        and obs_state_map.get("symptom:lesion_pointed_ends") != "TRUE"
    ):
        del obs_state_map["symptom:lesion_grey_centre_brown_border"]

    # 4. Derive lesion_presence if a specific lesion/spot/stripe/streak is present.
    _lesion_indicators = (
        "symptom:leaf_spots",
        "symptom:diamond_shaped_lesions",
        "symptom:round_oval_spots",
        "symptom:wavy_lesion_margins",
        "symptom:water_soaked_leaf_stripes",
        "symptom:narrow_translucent_streaks",
        "symptom:sheath_lesions",
        "symptom:irregular_grey_white_lesions_brown_margin",
        "symptom:neck_node_lesion",
        "symptom:black_stem_lesions",
    )
    if obs_state_map.get("symptom:lesion_presence") != "FALSE":
        if any(obs_state_map.get(k) == "TRUE" for k in _lesion_indicators):
            _set_obs(obs_state_map, explicit_keys, "symptom:lesion_presence", "TRUE")

    # 5. Expert-confirmed cause detection.
    if extract_expert_confirmed_causes(text):
        _set_obs(obs_state_map, explicit_keys, "context:cause_confirmed_by_expert", "TRUE")

    return obs_state_map


def lookup_logical_state(obs_state_map: Dict[str, str], concept_id: str) -> str:
    """Resolve observation state across canonical and legacy aliases without double counting."""
    direct = obs_state_map.get(concept_id)
    if direct in ("TRUE", "FALSE"):
        return direct
    for alias in OBS_ALIASES.get(concept_id, ()):
        val = obs_state_map.get(alias)
        if val in ("TRUE", "FALSE"):
            return val
    return direct or "UNKNOWN"


def expand_answered_observations(obs_state_map: Dict[str, str]) -> set[str]:
    """Return all confirmed observation IDs plus their canonical/legacy aliases."""
    confirmed: set[str] = set()
    for key, val in obs_state_map.items():
        if val in ("TRUE", "FALSE"):
            confirmed.add(key)
            confirmed.update(OBS_ALIASES.get(key, ()))
    return confirmed
