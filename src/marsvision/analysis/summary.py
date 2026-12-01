"""Generate a short scientific summary of an analysed Mars image.

Two modes:
  * template (default) — deterministic, no network, always works.
  * LLM (optional)     — calls the Claude API for richer prose if a key is set.

The crater-age hint uses a *very* simplified geomorphology heuristic: small,
dense, sharp craters suggest a younger / less-eroded surface; large, sparse,
degraded craters suggest an older surface. This is illustrative, not rigorous.
"""
from __future__ import annotations

import os

from .statistics import CraterStats


def _age_hint(stats: CraterStats) -> str:
    """Crude relative-age cue from crater size & density (see module docstring)."""
    if stats.total_craters == 0:
        return "indeterminate (no craters detected)"
    if stats.crater_density_per_km2 > 50 and stats.avg_diameter_m < 200:
        return "relatively young / well-preserved surface"
    if stats.avg_diameter_m > 1000:
        return "likely ancient, heavily-cratered highland terrain"
    return "intermediate surface age"


def template_summary(stats: CraterStats, terrain: str) -> str:
    """Build a readable paragraph purely from numbers — no API needed."""
    if stats.total_craters == 0:
        return (
            "No craters were confidently detected in this image. The surface appears "
            f"to be predominantly **{terrain}** terrain, suggesting either a smooth, "
            "recently-resurfaced region or imagery at a resolution too coarse to "
            "resolve impact features."
        )

    return (
        f"This image of the Martian surface contains **{stats.total_craters} detected "
        f"crater{'s' if stats.total_craters != 1 else ''}** across predominantly **{terrain}** terrain. "
        f"Crater diameters range from {stats.min_diameter_m:.0f} m to "
        f"{stats.max_diameter_m:.0f} m, with a mean of {stats.avg_diameter_m:.0f} m "
        f"(median {stats.median_diameter_m:.0f} m). "
        f"The local impact density is approximately "
        f"{stats.crater_density_per_km2:.1f} craters/km². "
        f"Based on crater size–frequency characteristics, this points to "
        f"{'an' if _age_hint(stats)[0] in 'aeiou' else 'a'} **{_age_hint(stats)}**. "
        f"The largest impact structure is centred near pixel "
        f"({stats.largest_crater_xy[0]:.0f}, {stats.largest_crater_xy[1]:.0f})."
    )


def llm_summary(stats: CraterStats, terrain: str, model: str = "claude-opus-4-8") -> str:
    """Optional richer summary via the Claude API. Falls back to template on any error."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return template_summary(stats, terrain)
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        prompt = (
            "You are a planetary geologist. In 3-4 sentences, write a scientific "
            "summary of a Mars satellite image with these measured properties:\n"
            f"- craters detected: {stats.total_craters}\n"
            f"- mean diameter: {stats.avg_diameter_m:.0f} m\n"
            f"- max diameter: {stats.max_diameter_m:.0f} m\n"
            f"- density: {stats.crater_density_per_km2:.1f} craters/km^2\n"
            f"- dominant terrain: {terrain}\n"
            "Be precise and avoid overclaiming."
        )
        msg = client.messages.create(
            model=model,
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    except Exception as exc:  # noqa: BLE001 - never let the app crash on summary
        return template_summary(stats, terrain) + f"\n\n_(LLM summary unavailable: {exc})_"


def generate_summary(stats: CraterStats, terrain: str, use_llm: bool = False,
                     model: str = "claude-opus-4-8") -> str:
    """Public entry point used by the app."""
    return llm_summary(stats, terrain, model) if use_llm else template_summary(stats, terrain)
