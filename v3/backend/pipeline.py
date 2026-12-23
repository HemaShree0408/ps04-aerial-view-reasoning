"""The full pipeline in three calls, shared by the API and the benchmark runner:

    guard(before, after)            -> guardrail result          (Stage 2)
    get_scene(before, after, id)    -> scene record, cached      (Stages 3-6)
    ask(scene, question, qid)       -> {"id", "answer", "region"} + details  (Stages 7-8)
"""
from . import config, query_parser, reasoning, scene as scene_mod, vlm


def guard(before, after, mode=None):
    """Returns {"status": "passed" | "rejected" | "unavailable" | "skipped", "allowed": bool, ...}.
    strict: block on rejection or VLM error.  warn: block only on rejection.  off: skip."""
    mode = (mode or config.GUARDRAIL_MODE).lower()
    if mode == "off":
        return {"status": "skipped", "allowed": True}
    from . import metadata_check
    r = metadata_check.check_images(before, after)       # satellite metadata in both files -> skip the VLM
    if r:
        return {"status": "passed", "allowed": True, **r}
    try:
        r = vlm.check_images(before, after)
        r["checked_by"] = vlm.model_name()
    except vlm.VLMError as e:
        # VLM image call failed: fall back to the local CLIP check
        try:
            from . import local_guard
            r = local_guard.check_images(before, after)
            r["vlm_error"] = str(e)[:200]
        except Exception as e2:
            return {"status": "unavailable", "allowed": mode != "strict",
                    "error": f"{str(e)[:200]} | local check failed: {str(e2)[:100]}"}
    return {"status": "passed" if r["usable_for_analysis"] else "rejected",
            "allowed": r["usable_for_analysis"], **r}


def get_scene(before, after, scene_id, use_cache=True):
    return scene_mod.analyse(before, after, scene_id, use_cache)


def official(result, qid):
    """Exactly the three fields of the submission format."""
    a = result["answer"]
    return {"id": qid, "answer": a if isinstance(a, int) else str(a).lower(), "region": result["region"]}


def ask(scene, question, qid, use_vlm=True):
    query, source = query_parser.parse(question, use_vlm)
    res = reasoning.answer(query, scene)
    return {**official(res, qid),
            "region_name": res["region_name"],
            "question": question,
            "question_type": query["question_type"],
            "damage_levels": query["damage_levels"],
            "parser": source,
            "query": query,
            "evidence_building_ids": res["evidence_building_ids"],
            "note": res["note"],
            "scene_id": scene["scene_id"]}
